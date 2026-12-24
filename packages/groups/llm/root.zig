// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-llm` — Portable `.qk.hpp` `qs.llm` kernel group (single-owner source and ABI).

const std = @import("std");
const common_header = @import("quickgroup_common_header");

pub const CORE_SOURCE: []const u8 = @embedFile("kernels/qs_llm_core.qk.hpp");
pub const ARGMAX_PARTIALS_SOURCE: []const u8 = @embedFile("kernels/qs_llm_argmax_partials.qk.hpp");
pub const TRANSCENDENTAL_SOURCE: []const u8 = @embedFile("kernels/qs_llm_transcendental.qk.hpp");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

/// Per-unit Metal math mode declared by `backends.tsv` (re-exported from single-owner parser).
pub const UnitMathMode = common_header.backends_tsv.UnitMathMode;
pub const ManifestError = common_header.backends_tsv.ParseError;
pub const lookupManifestMathMode = common_header.backends_tsv.lookupMathMode;

pub const CORE_MATH_MODE: UnitMathMode = lookupManifestMathMode(
    BACKENDS_MANIFEST,
    "kernels/qs_llm_core.qk.hpp",
) catch |err| @compileError("backends.tsv core math_mode error: " ++ @errorName(err));

pub const ARGMAX_PARTIALS_MATH_MODE: UnitMathMode = lookupManifestMathMode(
    BACKENDS_MANIFEST,
    "kernels/qs_llm_argmax_partials.qk.hpp",
) catch |err| @compileError("backends.tsv argmax_partials math_mode error: " ++ @errorName(err));

pub const TRANSCENDENTAL_MATH_MODE: UnitMathMode = lookupManifestMathMode(
    BACKENDS_MANIFEST,
    "kernels/qs_llm_transcendental.qk.hpp",
) catch |err| @compileError("backends.tsv transcendental math_mode error: " ++ @errorName(err));

const CORE_UNIT = common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, CORE_SOURCE);
const ARGMAX_PARTIALS_UNIT = common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, ARGMAX_PARTIALS_SOURCE);
const TRANSCENDENTAL_UNIT = common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, TRANSCENDENTAL_SOURCE);

/// Static compile-time assembled MSL translation units for `PipelineCache.getOrCompileBundle`.
pub const CORE_MSL: []const u8 = CORE_UNIT.source;
pub const ARGMAX_PARTIALS_MSL: []const u8 = ARGMAX_PARTIALS_UNIT.source;
pub const TRANSCENDENTAL_MSL: []const u8 = TRANSCENDENTAL_UNIT.source;

pub const HeaderInput = common_header.HeaderInput;
pub const CORE_HEADERS: []const HeaderInput = CORE_UNIT.headers;
pub const ARGMAX_PARTIALS_HEADERS: []const HeaderInput = ARGMAX_PARTIALS_UNIT.headers;
pub const TRANSCENDENTAL_HEADERS: []const HeaderInput = TRANSCENDENTAL_UNIT.headers;

pub const CORE_ENTRIES = [_][:0]const u8{
    "qs_llm_greedy_argmax_bf16",
    "qs_llm_greedy_argmax_f32",
    "qs_llm_gdn_step_bf16",
    "qs_llm_combine_bf16",
    "qs_llm_paged_kv_append_bf16",
    "qs_llm_kv_cow_copy_bf16",
};

pub const ARGMAX_PARTIALS_ENTRIES = [_][:0]const u8{
    "qs_llm_argmax_partials_f32",
};

pub const TRANSCENDENTAL_ENTRIES = [_][:0]const u8{
    "qs_llm_fused_gate_up_bf16",
    "qs_llm_moe_route_topk_bf16",
    "qs_llm_moe_route_topk_bf16_out_bf16",
    "qs_llm_rope_paged_kv_bf16",
    "qs_llm_rope_positions_bf16",
    "qs_llm_rope_positions_f32",
    "qs_llm_rmsnorm_residual_bf16",
    "qs_llm_paged_gqa_attn_bf16",
    "qs_llm_dense_gqa_attn_bf16",
};

// ── Single-source ABI constants & param structs matching `.qk.hpp` kernels (zero defaults) ──

/// Maximum attention/RoPE head dimension supported by `qs_llm_transcendental.qk.hpp`
/// (`QS_LLM_MAX_HEAD_DIM`, K30 single owner shared by kernel source and `src/ext/llm.zig`).
pub const MAX_HEAD_DIM: u32 = 256;

pub const ArgmaxParams = extern struct {
    B: u32,
    V: u32,
};

pub const ArgmaxPartialsParams = extern struct {
    B: u32,
    N: u32,
};

pub const GdnStepParams = extern struct {
    B: u32,
    H: u32,
    DK: u32,
    DV: u32,
};

pub const PagedAppendParams = extern struct {
    M: u32,
    HKV: u32,
    D: u32,
    total_slots: u32,
};

pub const KvCowCopyParams = extern struct {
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
    M: u32,
    H: u32,
    eps: f32,
    has_weight: u32,
};
pub const GateUpParams = extern struct {
    M: u32,
    I: u32,
    mode: u32,
    _pad: u32,
};

pub const MoeRouteParams = extern struct {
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

comptime {
    if (@sizeOf(ArgmaxParams) != 8) @compileError("ArgmaxParams ABI size mismatch");
    if (@offsetOf(ArgmaxParams, "B") != 0) @compileError("ArgmaxParams.B offset mismatch");
    if (@offsetOf(ArgmaxParams, "V") != 4) @compileError("ArgmaxParams.V offset mismatch");

    if (@sizeOf(ArgmaxPartialsParams) != 8) @compileError("ArgmaxPartialsParams ABI size mismatch");
    if (@offsetOf(ArgmaxPartialsParams, "B") != 0) @compileError("ArgmaxPartialsParams.B offset mismatch");
    if (@offsetOf(ArgmaxPartialsParams, "N") != 4) @compileError("ArgmaxPartialsParams.N offset mismatch");

    if (@sizeOf(GdnStepParams) != 16) @compileError("GdnStepParams ABI size mismatch");
    if (@offsetOf(GdnStepParams, "B") != 0) @compileError("GdnStepParams.B offset mismatch");
    if (@offsetOf(GdnStepParams, "H") != 4) @compileError("GdnStepParams.H offset mismatch");
    if (@offsetOf(GdnStepParams, "DK") != 8) @compileError("GdnStepParams.DK offset mismatch");
    if (@offsetOf(GdnStepParams, "DV") != 12) @compileError("GdnStepParams.DV offset mismatch");

    if (@sizeOf(PagedAppendParams) != 16) @compileError("PagedAppendParams ABI size mismatch");
    if (@offsetOf(PagedAppendParams, "M") != 0) @compileError("PagedAppendParams.M offset mismatch");
    if (@offsetOf(PagedAppendParams, "HKV") != 4) @compileError("PagedAppendParams.HKV offset mismatch");
    if (@offsetOf(PagedAppendParams, "D") != 8) @compileError("PagedAppendParams.D offset mismatch");
    if (@offsetOf(PagedAppendParams, "total_slots") != 12) @compileError("PagedAppendParams.total_slots offset mismatch");

    if (@sizeOf(KvCowCopyParams) != 32) @compileError("KvCowCopyParams ABI size mismatch");
    if (@offsetOf(KvCowCopyParams, "src_page") != 0) @compileError("KvCowCopyParams.src_page offset mismatch");
    if (@offsetOf(KvCowCopyParams, "dst_page") != 4) @compileError("KvCowCopyParams.dst_page offset mismatch");
    if (@offsetOf(KvCowCopyParams, "copy_tokens") != 8) @compileError("KvCowCopyParams.copy_tokens offset mismatch");
    if (@offsetOf(KvCowCopyParams, "page_size") != 12) @compileError("KvCowCopyParams.page_size offset mismatch");
    if (@offsetOf(KvCowCopyParams, "HKV") != 16) @compileError("KvCowCopyParams.HKV offset mismatch");
    if (@offsetOf(KvCowCopyParams, "D") != 20) @compileError("KvCowCopyParams.D offset mismatch");
    if (@offsetOf(KvCowCopyParams, "num_pages") != 24) @compileError("KvCowCopyParams.num_pages offset mismatch");
    if (@offsetOf(KvCowCopyParams, "_pad") != 28) @compileError("KvCowCopyParams._pad offset mismatch");

    if (@sizeOf(RmsResParams) != 16) @compileError("RmsResParams ABI size mismatch");
    if (@offsetOf(RmsResParams, "M") != 0) @compileError("RmsResParams.M offset mismatch");
    if (@offsetOf(RmsResParams, "H") != 4) @compileError("RmsResParams.H offset mismatch");
    if (@offsetOf(RmsResParams, "eps") != 8) @compileError("RmsResParams.eps offset mismatch");
    if (@offsetOf(RmsResParams, "has_weight") != 12) @compileError("RmsResParams.has_weight offset mismatch");
    if (@sizeOf(GateUpParams) != 16) @compileError("GateUpParams ABI size mismatch");
    if (@offsetOf(GateUpParams, "M") != 0) @compileError("GateUpParams.M offset mismatch");
    if (@offsetOf(GateUpParams, "I") != 4) @compileError("GateUpParams.I offset mismatch");
    if (@offsetOf(GateUpParams, "mode") != 8) @compileError("GateUpParams.mode offset mismatch");
    if (@offsetOf(GateUpParams, "_pad") != 12) @compileError("GateUpParams._pad offset mismatch");

    if (@sizeOf(MoeRouteParams) != 32) @compileError("MoeRouteParams ABI size mismatch");
    if (@offsetOf(MoeRouteParams, "M") != 0) @compileError("MoeRouteParams.M offset mismatch");
    if (@offsetOf(MoeRouteParams, "E") != 4) @compileError("MoeRouteParams.E offset mismatch");
    if (@offsetOf(MoeRouteParams, "K") != 8) @compileError("MoeRouteParams.K offset mismatch");
    if (@offsetOf(MoeRouteParams, "use_sigmoid") != 12) @compileError("MoeRouteParams.use_sigmoid offset mismatch");
    if (@offsetOf(MoeRouteParams, "has_bias") != 16) @compileError("MoeRouteParams.has_bias offset mismatch");
    if (@offsetOf(MoeRouteParams, "renorm") != 20) @compileError("MoeRouteParams.renorm offset mismatch");
    if (@offsetOf(MoeRouteParams, "route_scale") != 24) @compileError("MoeRouteParams.route_scale offset mismatch");
    if (@offsetOf(MoeRouteParams, "_pad") != 28) @compileError("MoeRouteParams._pad offset mismatch");

    if (@sizeOf(RopeKvParams) != 48) @compileError("RopeKvParams ABI size mismatch");
    if (@offsetOf(RopeKvParams, "M") != 0) @compileError("RopeKvParams.M offset mismatch");
    if (@offsetOf(RopeKvParams, "HQ") != 4) @compileError("RopeKvParams.HQ offset mismatch");
    if (@offsetOf(RopeKvParams, "HKV") != 8) @compileError("RopeKvParams.HKV offset mismatch");
    if (@offsetOf(RopeKvParams, "D") != 12) @compileError("RopeKvParams.D offset mismatch");
    if (@offsetOf(RopeKvParams, "rope_dims") != 16) @compileError("RopeKvParams.rope_dims offset mismatch");
    if (@offsetOf(RopeKvParams, "traditional") != 20) @compileError("RopeKvParams.traditional offset mismatch");
    if (@offsetOf(RopeKvParams, "has_qk_norm") != 24) @compileError("RopeKvParams.has_qk_norm offset mismatch");
    if (@offsetOf(RopeKvParams, "total_slots") != 28) @compileError("RopeKvParams.total_slots offset mismatch");
    if (@offsetOf(RopeKvParams, "eps") != 32) @compileError("RopeKvParams.eps offset mismatch");
    if (@offsetOf(RopeKvParams, "inv_freq_scale") != 36) @compileError("RopeKvParams.inv_freq_scale offset mismatch");
    if (@offsetOf(RopeKvParams, "pos_scale") != 40) @compileError("RopeKvParams.pos_scale offset mismatch");
    if (@offsetOf(RopeKvParams, "inv_freq_scale_lo") != 44) @compileError("RopeKvParams.inv_freq_scale_lo offset mismatch");

    if (@sizeOf(RopePositionsParams) != 96) @compileError("RopePositionsParams ABI size mismatch");
    if (@offsetOf(RopePositionsParams, "B") != 0) @compileError("RopePositionsParams.B offset mismatch");
    if (@offsetOf(RopePositionsParams, "H") != 4) @compileError("RopePositionsParams.H offset mismatch");
    if (@offsetOf(RopePositionsParams, "S") != 8) @compileError("RopePositionsParams.S offset mismatch");
    if (@offsetOf(RopePositionsParams, "D") != 12) @compileError("RopePositionsParams.D offset mismatch");
    if (@offsetOf(RopePositionsParams, "dims") != 16) @compileError("RopePositionsParams.dims offset mismatch");
    if (@offsetOf(RopePositionsParams, "traditional") != 20) @compileError("RopePositionsParams.traditional offset mismatch");
    if (@offsetOf(RopePositionsParams, "scale") != 24) @compileError("RopePositionsParams.scale offset mismatch");
    if (@offsetOf(RopePositionsParams, "inv_freq_scale") != 28) @compileError("RopePositionsParams.inv_freq_scale offset mismatch");
    if (@offsetOf(RopePositionsParams, "x_sb") != 32) @compileError("RopePositionsParams.x_sb offset mismatch");
    if (@offsetOf(RopePositionsParams, "x_sh") != 40) @compileError("RopePositionsParams.x_sh offset mismatch");
    if (@offsetOf(RopePositionsParams, "x_ss") != 48) @compileError("RopePositionsParams.x_ss offset mismatch");
    if (@offsetOf(RopePositionsParams, "o_sb") != 56) @compileError("RopePositionsParams.o_sb offset mismatch");
    if (@offsetOf(RopePositionsParams, "o_sh") != 64) @compileError("RopePositionsParams.o_sh offset mismatch");
    if (@offsetOf(RopePositionsParams, "o_ss") != 72) @compileError("RopePositionsParams.o_ss offset mismatch");
    if (@offsetOf(RopePositionsParams, "pos_sb") != 80) @compileError("RopePositionsParams.pos_sb offset mismatch");
    if (@offsetOf(RopePositionsParams, "inv_freq_scale_lo") != 88) @compileError("RopePositionsParams.inv_freq_scale_lo offset mismatch");
    if (@offsetOf(RopePositionsParams, "_pad") != 92) @compileError("RopePositionsParams._pad offset mismatch");

    if (@sizeOf(PagedAttnParams) != 48) @compileError("PagedAttnParams ABI size mismatch");
    if (@offsetOf(PagedAttnParams, "B") != 0) @compileError("PagedAttnParams.B offset mismatch");
    if (@offsetOf(PagedAttnParams, "SQ") != 4) @compileError("PagedAttnParams.SQ offset mismatch");
    if (@offsetOf(PagedAttnParams, "HQ") != 8) @compileError("PagedAttnParams.HQ offset mismatch");
    if (@offsetOf(PagedAttnParams, "HKV") != 12) @compileError("PagedAttnParams.HKV offset mismatch");
    if (@offsetOf(PagedAttnParams, "D") != 16) @compileError("PagedAttnParams.D offset mismatch");
    if (@offsetOf(PagedAttnParams, "page_size") != 20) @compileError("PagedAttnParams.page_size offset mismatch");
    if (@offsetOf(PagedAttnParams, "max_pages") != 24) @compileError("PagedAttnParams.max_pages offset mismatch");
    if (@offsetOf(PagedAttnParams, "is_causal") != 28) @compileError("PagedAttnParams.is_causal offset mismatch");
    if (@offsetOf(PagedAttnParams, "window_size") != 32) @compileError("PagedAttnParams.window_size offset mismatch");
    if (@offsetOf(PagedAttnParams, "scale") != 36) @compileError("PagedAttnParams.scale offset mismatch");
    if (@offsetOf(PagedAttnParams, "softcap") != 40) @compileError("PagedAttnParams.softcap offset mismatch");
    if (@offsetOf(PagedAttnParams, "num_pages") != 44) @compileError("PagedAttnParams.num_pages offset mismatch");

    if (@sizeOf(DenseAttnParams) != 96) @compileError("DenseAttnParams ABI size mismatch");
    if (@offsetOf(DenseAttnParams, "B") != 0) @compileError("DenseAttnParams.B offset mismatch");
    if (@offsetOf(DenseAttnParams, "HQ") != 4) @compileError("DenseAttnParams.HQ offset mismatch");
    if (@offsetOf(DenseAttnParams, "HKV") != 8) @compileError("DenseAttnParams.HKV offset mismatch");
    if (@offsetOf(DenseAttnParams, "SQ") != 12) @compileError("DenseAttnParams.SQ offset mismatch");
    if (@offsetOf(DenseAttnParams, "SK") != 16) @compileError("DenseAttnParams.SK offset mismatch");
    if (@offsetOf(DenseAttnParams, "D") != 20) @compileError("DenseAttnParams.D offset mismatch");
    if (@offsetOf(DenseAttnParams, "causal_offset") != 24) @compileError("DenseAttnParams.causal_offset offset mismatch");
    if (@offsetOf(DenseAttnParams, "is_causal") != 28) @compileError("DenseAttnParams.is_causal offset mismatch");
    if (@offsetOf(DenseAttnParams, "window_size") != 32) @compileError("DenseAttnParams.window_size offset mismatch");
    if (@offsetOf(DenseAttnParams, "scale") != 36) @compileError("DenseAttnParams.scale offset mismatch");
    if (@offsetOf(DenseAttnParams, "softcap") != 40) @compileError("DenseAttnParams.softcap offset mismatch");
    if (@offsetOf(DenseAttnParams, "_pad") != 44) @compileError("DenseAttnParams._pad offset mismatch");
    if (@offsetOf(DenseAttnParams, "k_sb") != 48) @compileError("DenseAttnParams.k_sb offset mismatch");
    if (@offsetOf(DenseAttnParams, "k_sh") != 56) @compileError("DenseAttnParams.k_sh offset mismatch");
    if (@offsetOf(DenseAttnParams, "k_ss") != 64) @compileError("DenseAttnParams.k_ss offset mismatch");
    if (@offsetOf(DenseAttnParams, "v_sb") != 72) @compileError("DenseAttnParams.v_sb offset mismatch");
    if (@offsetOf(DenseAttnParams, "v_sh") != 80) @compileError("DenseAttnParams.v_sh offset mismatch");
    if (@offsetOf(DenseAttnParams, "v_ss") != 88) @compileError("DenseAttnParams.v_ss offset mismatch");
}
