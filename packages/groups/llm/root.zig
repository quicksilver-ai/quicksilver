// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-llm` — Composable KGDAG + portable `.qk.hpp` `qs.llm` kernel group (single-owner source and ABI).

const common_header = @import("quickgroup_common_header");
pub const llm_abi = @import("qs_llm_abi.zig");
/// The generated kernels that the host code of `src/llm.zig` and `src/kv.zig` dispatches.
pub const llm_kernels = @import("llm_kernels.zig");
pub const kv_kernels = @import("kv_kernels.zig");

pub const ARGMAX_PARTIALS_SOURCE: []const u8 = @embedFile("kernels/qs_llm_argmax_partials.qk.hpp");
pub const TRANSCENDENTAL_CORE_SOURCE: []const u8 = @embedFile("kernels/llm_transcendental_core.qkh.hpp");
pub const ABI_HEADER_FILE: []const u8 = @embedFile("kernels/qs_llm_abi.h");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");

/// Per-unit Metal math mode declared by `backends.tsv` (re-exported from single-owner parser).
pub const UnitMathMode = common_header.backends_tsv.UnitMathMode;
pub const ManifestError = common_header.backends_tsv.ParseError;
pub const lookupManifestMathMode = common_header.backends_tsv.lookupMathMode;

pub const ARGMAX_PARTIALS_MATH_MODE: UnitMathMode = lookupManifestMathMode(
    BACKENDS_MANIFEST,
    "kernels/qs_llm_argmax_partials.qk.hpp",
) catch |err| @compileError("backends.tsv argmax_partials math_mode error: " ++ @errorName(err));

const LLM_ABI_INLINE_HEADER: common_header.InlineHeader = .{
    .marker = llm_abi.HEADER_MARKER,
    .path = llm_abi.HEADER_PATH,
    .source = llm_abi.PORTABLE_HEADER,
};

const ARGMAX_PARTIALS_UNIT = common_header.inlineHeaderStatic(
    common_header.assembleStaticUnit(common_header.QS_KERNEL_HEADER_PATH, common_header.QS_KERNEL_HEADER, ARGMAX_PARTIALS_SOURCE),
    LLM_ABI_INLINE_HEADER,
);

/// Static compile-time assembled MSL translation unit for AMD-shared `qs_llm_argmax_partials_f32`.
pub const ARGMAX_PARTIALS_MSL: []const u8 = ARGMAX_PARTIALS_UNIT.source;

pub const HeaderInput = common_header.HeaderInput;
pub const ARGMAX_PARTIALS_HEADERS: []const HeaderInput = ARGMAX_PARTIALS_UNIT.headers;

pub const CORE_ENTRIES = [_][:0]const u8{
    "qs_fus__llm_greedy_argmax_bf16",
    "qs_fus__llm_greedy_argmax_f32",
    "qs_fus__llm_gdn_step_bf16",
    "qs_fus__llm_combine_bf16",
    "qs_fus__llm_paged_kv_append_bf16",
    "qs_fus__llm_kv_cow_copy_bf16",
};

pub const ARGMAX_PARTIALS_ENTRIES = [_][:0]const u8{
    "qs_llm_argmax_partials_f32",
};

pub const TRANSCENDENTAL_ENTRIES = [_][:0]const u8{
    "qs_fus__llm_fused_gate_up_bf16",
    "qs_fus__llm_moe_route_topk_bf16",
    "qs_fus__llm_moe_route_topk_bf16_out_bf16",
    "qs_fus__llm_rope_paged_kv_bf16",
    "qs_fus__llm_rope_positions_bf16",
    "qs_fus__llm_rope_positions_f32",
    "qs_fus__llm_rmsnorm_residual_bf16",
    "qs_fus__llm_paged_gqa_attn_bf16",
    "qs_fus__llm_dense_gqa_attn_bf16",
};

/// Maximum attention/RoPE head dimension supported by `llm_transcendental_core.qkh.hpp`
/// (`QS_LLM_MAX_HEAD_DIM`, K30 single owner shared by kernel source and `src/llm.zig`).
pub const MAX_HEAD_DIM: u32 = 256;

/// Single-owner launch ABI constants & param structs re-exported from `qs_llm_abi.zig` (`#519` D1).
pub const TG_WIDTH: u32 = llm_abi.TG_WIDTH;
pub const ArgmaxParams = llm_abi.ArgmaxParams;
pub const ArgmaxPartialsParams = llm_abi.ArgmaxPartialsParams;
pub const GdnStepParams = llm_abi.GdnStepParams;
pub const PagedAppendParams = llm_abi.PagedAppendParams;
pub const KvCowCopyParams = llm_abi.KvCowCopyParams;
pub const RmsResParams = llm_abi.RmsResParams;
pub const GateUpParams = llm_abi.GateUpParams;
pub const MoeRouteParams = llm_abi.MoeRouteParams;
pub const RopeKvParams = llm_abi.RopeKvParams;
pub const RopePositionsParams = llm_abi.RopePositionsParams;
pub const PagedAttnParams = llm_abi.PagedAttnParams;
pub const DenseAttnParams = llm_abi.DenseAttnParams;
