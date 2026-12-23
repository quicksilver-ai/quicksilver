// SPDX-License-Identifier: Apache-2.0
//! Single authoritative comptime table of static Metal kernel units and compile options.
//!
//! Both the host AOT precompiler (`scripts/qs_aot.zig`) and the runtime (`quicksilver`)
//! read this exact table so unit membership, exact source bytes, math modes, Metal std,
//! and compiler macros cannot drift apart.

const std = @import("std");
const math_mode = @import("math_mode");
const kg_elem = @import("quickgroup_elem");
const kg_llm = @import("quickgroup_llm");
const kg_ops = @import("quickgroup_ops");
const kg_nax = @import("quickgroup_nax");
const kg_formats_msl = @import("quickgroup_formats_msl");
const kg_common_smoke_msl = @import("quickgroup_common_smoke_msl");
const kg_attn_msl = @import("quickgroup_attn_msl");
const kg_fusion_msl = @import("quickgroup_fusion_msl");
const kg_fusion_standalone_msl = @import("quickgroup_fusion_standalone_msl");
const kg_gather_msl = @import("quickgroup_gather_msl");
const kg_ops_steel_msl = @import("quickgroup_ops_steel_msl");
const kg_elem_mlx_msl = @import("quickgroup_elem_mlx_msl");
const kg_elem_stock_msl = @import("quickgroup_elem_stock_msl");

/// Single-owner math-mode and Metal-std definitions re-exported from `src/backend/math_mode.zig`.
pub const MetalStd = math_mode.MetalStd;
pub const MathMode = math_mode.MathMode;
pub const MetalApiMathMode = math_mode.MetalApiMathMode;
pub const MetalFpFunctions = math_mode.MetalFpFunctions;
pub const MACRO_REQUIRE_PRECISE = math_mode.MACRO_REQUIRE_PRECISE;
pub const MACRO_FP_CONTRACT_ON = math_mode.MACRO_FP_CONTRACT_ON;
pub const MACRO_FAST_MATH = math_mode.MACRO_FAST_MATH;
pub const CompileOptions = math_mode.MetalCompileOptions;

pub const AotPolicy = enum {
    precompiled,
    jit_only,
};

/// Single authoritative owner of Metal AOT and JIT compile options (delegates to `math_mode.zig`).
/// Both `scripts/qs_aot.zig` (AOT) and `src/backend/metal.zig` -> `src/c/qs_metal.m` (JIT)
/// consume this function directly.
pub fn compileOptions(mode: MathMode, metal_std: MetalStd) CompileOptions {
    return math_mode.metalCompileOptions(mode, metal_std);
}

pub const UnitId = enum {
    qs_nax_ops,
    qs_mlx_nax_qmm,
    qs_mlx_nax_sdpa,
    qs_mlx_nax_gemm_thin,
    qs_mlx_nax_gemm_splitk,
    qs_mlx_nax_gemm_fused,
    qs_mlx_nax_splitk_accum,
    qs_mxfp,
    kg_elem_unary_binary,
    kg_elem_movement,
    kg_elem_reduce_tile,
    kg_elem_index_sort_quant,
    kg_elem_nn_sdpa,
    kg_ops_copy,
    kg_ops_layout,
    kg_ops_norm_reduce,
    kg_ops_matmul_mlx,
    kg_ops_matmul,
    kg_ops_sdpa,
    kg_llm_core,
    kg_llm_argmax_partials,
    kg_llm_transcendental,
    kg_formats_decode,
    kg_formats_quant,
    kg_common_smoke,
    kg_attn_merge,
    kg_attn_dense_nax_bf16,
    kg_attn_lane_bf16,
    kg_attn_qkv_packed_bf16,
    kg_fusion_moe_group_dedup,
    kg_fusion_head_pick,
    kg_gather_offsets,
    kg_gather_quantized,
    kg_gather_quantized_nax,
    kg_gather_fp_quantized,
    kg_gather_fp_quantized_nax,
    kg_gather_quantized_qmm,
    kg_gather_quantized_qmv_bf16,
    kg_gather_quantized_qmm_nax,
    kg_gather_quantized_qmm_f32,
    kg_gather_quantized_qmv_f32,
    kg_gather_quantized_qmm_f32_nax,
    kg_gather_quantized_qmm_f16,
    kg_gather_quantized_qmv_f16,
    kg_gather_quantized_qmm_f16_nax,
    kg_ops_steel_gemm_f32,
    kg_ops_steel_gemm_f32_nax,
    kg_ops_steel_gemm_splitk_f32_nax,
    kg_ops_gemv_f32,
    kg_ops_steel_gemm_bf16,
    kg_ops_steel_gemm_bf16_nax,
    kg_ops_steel_gemm_splitk_bf16_nax,
    kg_ops_steel_gemm_thin_bf16_nax,
    kg_ops_gemv_bf16,
    kg_ops_steel_gemm_f16,
    kg_ops_steel_gemm_f16_nax,
    kg_ops_steel_gemm_splitk_f16_nax,
    kg_ops_steel_gemm_thin_f16_nax,
    kg_ops_gemv_f16,
    kg_ops_dot,
    kg_ops_rope_mlx,
    kg_ops_sdpa_vector_bf16,
    kg_ops_rms_norm_mlx,
    kg_ops_layer_norm_mlx,
    kg_elem_unary_mlx,
    kg_elem_mlx_copy_same,
    kg_elem_mlx_copy_cast_to_bf16,
    kg_elem_mlx_copy_cast_to_float,
    kg_elem_mlx_copy_cast_to_i8,
    kg_elem_mlx_copy_cast_to_i16,
    kg_elem_mlx_copy_cast_to_i32,
    kg_elem_mlx_copy_cast_to_i64,
    kg_elem_mlx_sort,
    kg_elem_mlx_binary_float,
    kg_elem_mlx_binary_int,
    kg_elem_mlx_binary_cmp,
    kg_ops_steel_attention_nax_bf16,
    kg_ops_dequantize_mlx,
    kg_ops_fp_dequantize_mlx,
    kg_ops_arg_reduce_mlx,
    kg_ops_softmax_mlx,
    kg_ops_sdpa_vector_f16,
    kg_ops_sdpa_vector_f32,
    kg_ops_steel_attn_f16,
    kg_ops_steel_attn_f32,
    kg_ops_steel_attn_nax_f16,
    kg_ops_steel_attn_nax_f32,
    kg_elem_mlx_reduce_sum_prod,
    kg_elem_mlx_reduce_minmax,
    kg_elem_mlx_reduce_bool,
    kg_ops_conv_mlx,
    kg_ops_steel_conv_mlx,
    kg_ops_steel_conv_general_mlx,
    kg_ops_quantize_mlx,
    kg_ops_fp_quantize_mlx,
    kg_ops_mlx_arange,
    kg_ops_mlx_binary_two,
    kg_ops_mlx_copy,
    kg_ops_mlx_cross_entropy,
    kg_ops_mlx_fft,
    kg_ops_mlx_gated_delta_update,
    kg_ops_mlx_gated_delta_update_nax,
    kg_ops_mlx_gated_delta_update_nax_vjp,
    kg_ops_mlx_gated_delta_update_vjp,
    kg_ops_mlx_gather_mm_offsets,
    kg_ops_mlx_gemv_masked,
    kg_ops_mlx_logsumexp,
    kg_ops_mlx_random,
    kg_ops_mlx_scaled_dot_product_attention,
    kg_ops_mlx_scaled_dot_product_attention_vjp,
    kg_ops_mlx_scan,
    kg_ops_mlx_searchsorted,
    kg_ops_mlx_sort,
    kg_ops_mlx_steel_attention,
    kg_ops_mlx_steel_attention_nax,
    kg_ops_mlx_steel_conv_3d,
    kg_ops_mlx_steel_gemm_gather,
    kg_ops_mlx_steel_gemm_gather_nax,
    kg_ops_mlx_steel_gemm_masked,
    kg_ops_mlx_steel_gemm_segmented,
    kg_ops_mlx_steel_gemm_segmented_nax,
    kg_ops_mlx_ternary,
    kg_ops_mlx_all_arg_reduce,
    kg_ops_mlx_all_binary,
    kg_ops_mlx_all_dot,
    kg_ops_mlx_all_fp_quantized,
    kg_ops_mlx_all_fp_quantized_nax,
    kg_ops_mlx_all_gemv,
    kg_ops_mlx_all_layer_norm,
    kg_ops_mlx_all_quantized,
    kg_ops_mlx_all_quantized_nax,
    kg_ops_mlx_all_reduce,
    kg_ops_mlx_all_rms_norm,
    kg_ops_mlx_all_rope,
    kg_ops_mlx_all_softmax,
    kg_ops_mlx_all_steel_gemm_fused,
    kg_ops_mlx_all_steel_gemm_fused_nax,
    kg_ops_mlx_all_steel_gemm_splitk,
    kg_ops_mlx_all_steel_gemm_splitk_nax,
    kg_ops_mlx_all_steel_gemm_thin_nax,
    kg_ops_mlx_all_unary,
    kg_ops_mlx_all_fence,
};

pub const HeaderInput = kg_llm.HeaderInput;

pub const Unit = struct {
    id: ?UnitId = null,
    name: []const u8,
    fn_name: ?[:0]const u8 = null,
    entries: []const [:0]const u8 = &.{},
    headers: []const HeaderInput = &.{},
    source: []const u8,
    modes: []const MathMode,
    metal_std: MetalStd,
    aot: AotPolicy = .precompiled,
    jit_reason: ?[]const u8 = null,
    is_generated: bool = false,
};

/// Single-owner mapping from `quickgroup_llm.UnitMathMode` to `MathMode`.
/// `mlx_safe` is Metal-only (`MTLMathModeSafe` + `QS_FP_CONTRACT_ON=1`); non-Metal backends
/// resolve `.mlx_safe` to `.precise`.
pub fn llmUnitMathMode(is_metal: bool, declared: kg_llm.UnitMathMode) MathMode {
    return switch (declared) {
        .precise => .precise,
        .mlx_safe => if (is_metal) .mlx_safe else .precise,
    };
}

/// Single-owner tile geometry for NAX BF16 split-K and fused GEMM specializations
/// (shared with `src/mlx_nax_gemm.zig` so AOT unit instantiation and runtime dispatch cannot drift).
pub const NaxGemmTile = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

pub const nax_splitk_tiles = [_]NaxGemmTile{
    .{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2 },
    .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2 },
    .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4 },
    .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4 },
};

pub const nax_fused_tiles = [_]NaxGemmTile{
    .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4 },
    .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2 },
    .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4 },
    .{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4 },
    .{ .bm = 64, .bn = 128, .bk = 64, .wm = 2, .wn = 4 },
};

/// Single-owner comptime kernel symbol name for collapsed NAX split-K and fused GEMM entries.
pub fn naxGemmFnName(
    comptime prefix: []const u8,
    comptime t: NaxGemmTile,
    comptime tb: bool,
    comptime am: bool,
    comptime an: bool,
) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        return std.fmt.comptimePrint("{s}{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_{s}_{s}_bf16", .{
            prefix,
            if (tb) "nt" else "nn",
            t.bm,
            t.bn,
            t.bk,
            t.wm,
            t.wn,
            if (am) "am1" else "am0",
            if (an) "an1" else "an0",
        });
    }
}

fn buildCollapsedNaxUnit(
    comptime body: []const u8,
    comptime prefix: []const u8,
    comptime impl_fn: []const u8,
    comptime tiles: []const NaxGemmTile,
) []const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        var out: []const u8 = kg_nax.GEMM_COMMON_MSL ++ "\n" ++ body ++ "\n";
        for (tiles) |t| {
            const args = std.fmt.comptimePrint("{d}, {d}, {d}, {d}, {d}", .{ t.bm, t.bn, t.bk, t.wm, t.wn });
            for ([_]bool{ false, true }) |tb| {
                for ([_]bool{ false, true }) |am| {
                    for ([_]bool{ false, true }) |an| {
                        const fn_name = naxGemmFnName(prefix, t, tb, am, an);
                        out = out ++ "QS_INSTANTIATE_KERNEL(\"" ++ fn_name ++ "\", " ++ impl_fn ++ ", bfloat, " ++ args ++ ", false, " ++
                            (if (tb) "true" else "false") ++ ", " ++
                            (if (am) "true" else "false") ++ ", " ++
                            (if (an) "true" else "false") ++ ", float)\n";
                    }
                }
            }
        }
        return out;
    }
}

const nax_gemm_splitk_all_msl = buildCollapsedNaxUnit(
    kg_nax.GEMM_SPLITK_MSL,
    "qs_mlx_gemm_splitk_nax_",
    "qs_mlx_gemm_splitk_nax_impl",
    &nax_splitk_tiles,
);

const nax_gemm_fused_all_msl = buildCollapsedNaxUnit(
    kg_nax.GEMM_FUSED_MSL,
    "qs_mlx_gemm_fused_nax_",
    "qs_mlx_gemm_fused_nax_impl",
    &nax_fused_tiles,
);

const nax_splitk_accum_msl: []const u8 = kg_nax.SPLITK_ACCUM_MSL;

/// Static Metal compilation units (including Tier 2 collapsed NAX split-K and fused
/// specializations, `qs_mlx_nax_splitk_accum`, `qs_mxfp`, and `.mlx_stock` entries for
/// the 19 `mlx_*`-reachable units under `#562` D1 / `#919`).
pub const static_units = [_]Unit{
    .{
        .id = .qs_nax_ops,
        .name = "qs_nax_ops.metal",
        .source = kg_nax.NAX_OPS_MSL,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_qmm,
        .name = "qs_mlx_nax_qmm.metal",
        .source = kg_nax.QMM_MSL,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_sdpa,
        .name = "qs_mlx_nax_sdpa.metal",
        .source = kg_nax.SDPA_MSL,
        // Site 7 (#520 D5 exception): D=256 full NAX loses +5.0%..+6.7% in `.mlx_safe` and +3.0%..+5.6% in `.precise`.
        .modes = &.{ .precise, .fast, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_gemm_thin,
        .name = "qs_mlx_nax_gemm_thin.metal",
        .source = kg_nax.GEMM_THIN_MSL,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_gemm_splitk,
        .name = "qs_mlx_nax_gemm_splitk.metal",
        .source = nax_gemm_splitk_all_msl,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_gemm_fused,
        .name = "qs_mlx_nax_gemm_fused.metal",
        .source = nax_gemm_fused_all_msl,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_splitk_accum,
        .name = "qs_mlx_nax_splitk_accum.metal",
        .source = nax_splitk_accum_msl,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .qs_mxfp,
        .name = "qs_mxfp.metal",
        .source = kg_nax.MXFP_MSL,
        // Site 3 (#520 D5 exception): M5 Ultra two-process ABBA shows `.mlx_safe` regresses
        // `mxfp8_qmv_m8_4k` (+10.0%/+10.3%), `mxfp8_qmv_m1_4k` (+6.4%/+5.8%), `mxfp4_qmv_m1_4k` (+2.9%/+2.8%).
        .modes = &.{ .mlx_safe, .fast, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_elem_unary_binary,
        .name = "qs_elem_unary_binary.qk.hpp",
        .source = kg_elem.UNARY_BINARY_MSL,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_movement,
        .name = "qs_elem_movement.qk.hpp",
        .source = kg_elem.MOVEMENT_MSL,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_reduce_tile,
        .name = "qs_elem_reduce_tile.qk.hpp",
        .source = kg_elem.REDUCE_TILE_MSL,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_index_sort_quant,
        .name = "qs_elem_index_sort_quant.qk.hpp",
        .source = kg_elem.INDEX_SORT_QUANT_MSL,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_nn_sdpa,
        .name = "qs_elem_nn_sdpa.qk.hpp",
        .source = kg_elem.NN_SDPA_MSL,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_copy,
        .name = "qs_ops_copy.qk.hpp",
        .source = kg_ops.COPY_MSL,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_layout,
        .name = "qs_ops_layout.qk.hpp",
        .source = kg_ops.LAYOUT_MSL,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_norm_reduce,
        .name = "qs_ops_norm_reduce.qk.hpp",
        .source = kg_ops.NORM_REDUCE_MSL,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_matmul_mlx,
        .name = "qs_ops_matmul_mlx.qk.hpp",
        .source = kg_ops.MATMUL_MLX_MSL,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_matmul,
        .name = "qs_ops_matmul.qk.hpp",
        .source = kg_ops.MATMUL_MSL,
        .modes = &.{ .precise, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_sdpa,
        .name = "qs_ops_sdpa.qk.hpp",
        .source = kg_ops.SDPA_MSL,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_llm_core,
        .name = "qs_llm_core.qk.hpp",
        .entries = &kg_llm.CORE_ENTRIES,
        .headers = kg_llm.CORE_HEADERS,
        .source = kg_llm.CORE_MSL,
        .modes = &.{llmUnitMathMode(true, kg_llm.CORE_MATH_MODE)},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_llm_argmax_partials,
        .name = "qs_llm_argmax_partials.qk.hpp",
        .entries = &kg_llm.ARGMAX_PARTIALS_ENTRIES,
        .headers = kg_llm.ARGMAX_PARTIALS_HEADERS,
        .source = kg_llm.ARGMAX_PARTIALS_MSL,
        .modes = &.{llmUnitMathMode(true, kg_llm.ARGMAX_PARTIALS_MATH_MODE)},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_llm_transcendental,
        .name = "qs_llm_transcendental.qk.hpp",
        .entries = &kg_llm.TRANSCENDENTAL_ENTRIES,
        .headers = kg_llm.TRANSCENDENTAL_HEADERS,
        .source = kg_llm.TRANSCENDENTAL_MSL,
        .modes = &.{llmUnitMathMode(true, kg_llm.TRANSCENDENTAL_MATH_MODE)},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_formats_decode,
        .name = "qs_formats_decode.qk.hpp",
        .source = kg_formats_msl.FORMATS_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_formats_quant,
        .name = "qs_formats_quant.qk.hpp",
        .source = kg_formats_msl.FORMATS_QUANT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_fusion_moe_group_dedup,
        .name = "qs_fusion_moe_group_dedup.qk.hpp",
        .source = kg_fusion_standalone_msl.MOE_GROUP_DEDUP_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_fusion_head_pick,
        .name = "qs_fusion_head_pick.qk.hpp",
        .source = kg_fusion_standalone_msl.HEAD_PICK_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_common_smoke,
        .name = "qs_smoke_kernel.qk.hpp",
        .source = kg_common_smoke_msl.SMOKE_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_attn_merge,
        .name = "attn_merge.qk.hpp",
        .source = kg_attn_msl.MERGE_UNIT_MSL,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_attn_dense_nax_bf16,
        .name = "attn_dense_nax_bf16.metal",
        .source = kg_attn_msl.DENSE_NAX_UNIT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_attn_lane_bf16,
        .name = "attn_lane_bf16.metal",
        .source = kg_attn_msl.LANE_UNIT_MSL,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_attn_qkv_packed_bf16,
        .name = "attn_qkv_packed_bf16.metal",
        .source = kg_attn_msl.QKV_PACKED_UNIT_MSL,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_gather_offsets,
        .name = "qs_mlx_gather_offsets.metal",
        .source = kg_gather_msl.qs_mlx_gather_offsets,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_quantized,
        .name = "qs_mlx_quantized_gather.metal",
        .source = kg_gather_msl.qs_mlx_quantized_gather,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_quantized_nax,
        .name = "qs_mlx_quantized_gather_nax.metal",
        .source = kg_gather_msl.qs_mlx_quantized_gather_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_gather_fp_quantized,
        .name = "qs_mlx_fp_gather.metal",
        .source = kg_gather_msl.qs_mlx_fp_gather,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_fp_quantized_nax,
        .name = "qs_mlx_fp_gather_nax.metal",
        .source = kg_gather_msl.qs_mlx_fp_gather_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_gather_quantized_qmm,
        .name = "qs_mlx_quantized_qmm.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmm,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_quantized_qmv_bf16,
        .name = "qs_mlx_quantized_qmv_bf16.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmv_bf16,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_quantized_qmm_nax,
        .name = "qs_mlx_quantized_qmm_nax.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmm_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_gather_quantized_qmm_f32,
        .name = "qs_mlx_quantized_qmm_f32.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmm_f32,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_quantized_qmv_f32,
        .name = "qs_mlx_quantized_qmv_f32.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmv_f32,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_quantized_qmm_f32_nax,
        .name = "qs_mlx_quantized_qmm_f32_nax.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmm_f32_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_gather_quantized_qmm_f16,
        .name = "qs_mlx_quantized_qmm_f16.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmm_f16,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_quantized_qmv_f16,
        .name = "qs_mlx_quantized_qmv_f16.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmv_f16,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_gather_quantized_qmm_f16_nax,
        .name = "qs_mlx_quantized_qmm_f16_nax.metal",
        .source = kg_gather_msl.qs_mlx_quantized_qmm_f16_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_steel_gemm_f32,
        .name = "qs_mlx_steel_gemm_f32.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_f32,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_gemm_f32_nax,
        .name = "qs_mlx_steel_gemm_f32_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_f32_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_steel_gemm_splitk_f32_nax,
        .name = "qs_mlx_steel_gemm_splitk_f32_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_splitk_f32_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_gemv_f32,
        .name = "qs_mlx_gemv_f32.metal",
        .source = kg_ops_steel_msl.qs_mlx_gemv_f32,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_gemm_bf16,
        .name = "qs_mlx_steel_gemm_bf16.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_bf16,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_gemm_bf16_nax,
        .name = "qs_mlx_steel_gemm_bf16_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_bf16_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_steel_gemm_splitk_bf16_nax,
        .name = "qs_mlx_steel_gemm_splitk_bf16_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_splitk_bf16_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_steel_gemm_thin_bf16_nax,
        .name = "qs_mlx_steel_gemm_thin_bf16_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_thin_bf16_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_gemv_bf16,
        .name = "qs_mlx_gemv_bf16.metal",
        .source = kg_ops_steel_msl.qs_mlx_gemv_bf16,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_gemm_f16,
        .name = "qs_mlx_steel_gemm_f16.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_f16,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_gemm_f16_nax,
        .name = "qs_mlx_steel_gemm_f16_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_f16_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_steel_gemm_splitk_f16_nax,
        .name = "qs_mlx_steel_gemm_splitk_f16_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_splitk_f16_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_steel_gemm_thin_f16_nax,
        .name = "qs_mlx_steel_gemm_thin_f16_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_thin_f16_nax,
        .modes = &.{.mlx_safe},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_gemv_f16,
        .name = "qs_mlx_gemv_f16.metal",
        .source = kg_ops_steel_msl.qs_mlx_gemv_f16,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_dot,
        .name = "qs_mlx_dot.metal",
        .source = kg_ops_steel_msl.qs_mlx_dot,
        .modes = &.{.mlx_safe},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_rope_mlx,
        .name = "qs_mlx_rope.metal",
        .source = kg_ops_steel_msl.qs_mlx_rope,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_sdpa_vector_bf16,
        .name = "qs_mlx_sdpa_vector_bf16.metal",
        .source = kg_ops_steel_msl.qs_mlx_sdpa_vector_bf16,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_rms_norm_mlx,
        .name = "qs_mlx_rms_norm.metal",
        .source = kg_ops_steel_msl.qs_mlx_rms_norm,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_layer_norm_mlx,
        .name = "qs_mlx_layer_norm.metal",
        .source = kg_ops_steel_msl.qs_mlx_layer_norm,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_unary_mlx,
        .name = "qs_mlx_unary.metal",
        .source = kg_elem_stock_msl.qs_mlx_unary,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_copy_same,
        .name = "qs_mlx_copy_same.metal",
        .source = kg_elem_stock_msl.qs_mlx_copy_same,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_copy_cast_to_bf16,
        .name = "qs_mlx_copy_cast_to_bf16.metal",
        .source = kg_elem_stock_msl.qs_mlx_copy_cast_to_bf16,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_copy_cast_to_float,
        .name = "qs_mlx_copy_cast_to_float.metal",
        .source = kg_elem_stock_msl.qs_mlx_copy_cast_to_float,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_copy_cast_to_i8,
        .name = "qs_mlx_copy_cast_to_i8.metal",
        .source = kg_elem_stock_msl.qs_mlx_copy_cast_to_i8,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_copy_cast_to_i16,
        .name = "qs_mlx_copy_cast_to_i16.metal",
        .source = kg_elem_stock_msl.qs_mlx_copy_cast_to_i16,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_copy_cast_to_i32,
        .name = "qs_mlx_copy_cast_to_i32.metal",
        .source = kg_elem_stock_msl.qs_mlx_copy_cast_to_i32,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_copy_cast_to_i64,
        .name = "qs_mlx_copy_cast_to_i64.metal",
        .source = kg_elem_stock_msl.qs_mlx_copy_cast_to_i64,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_sort,
        .name = "qs_mlx_sort.metal",
        .source = kg_elem_stock_msl.qs_mlx_sort,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_dequantize_mlx,
        .name = "qs_mlx_dequantize.metal",
        .source = kg_ops_steel_msl.qs_mlx_dequantize,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_binary_float,
        .name = "qs_mlx_binary_float.metal",
        .source = kg_elem_mlx_msl.qs_mlx_binary_float,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_binary_int,
        .name = "qs_mlx_binary_int.metal",
        .source = kg_elem_mlx_msl.qs_mlx_binary_int,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_binary_cmp,
        .name = "qs_mlx_binary_cmp.metal",
        .source = kg_elem_mlx_msl.qs_mlx_binary_cmp,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_attention_nax_bf16,
        .name = "qs_mlx_steel_attention_nax_bf16.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_attention_nax_bf16,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_fp_dequantize_mlx,
        .name = "qs_mlx_fp_dequantize.metal",
        .source = kg_ops_steel_msl.qs_mlx_fp_dequantize,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_arg_reduce_mlx,
        .name = "qs_mlx_arg_reduce.metal",
        .source = kg_ops_steel_msl.qs_mlx_arg_reduce,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_softmax_mlx,
        .name = "qs_mlx_softmax.metal",
        .source = kg_ops_steel_msl.qs_mlx_softmax,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_sdpa_vector_f16,
        .name = "qs_mlx_sdpa_vector_f16.metal",
        .source = kg_ops_steel_msl.qs_mlx_sdpa_vector_f16,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_sdpa_vector_f32,
        .name = "qs_mlx_sdpa_vector_f32.metal",
        .source = kg_ops_steel_msl.qs_mlx_sdpa_vector_f32,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_attn_f16,
        .name = "qs_mlx_steel_attn_f16.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_attn_f16,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_attn_f32,
        .name = "qs_mlx_steel_attn_f32.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_attn_f32,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_attn_nax_f16,
        .name = "qs_mlx_steel_attn_nax_f16.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_attn_nax_f16,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_steel_attn_nax_f32,
        .name = "qs_mlx_steel_attn_nax_f32.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_attn_nax_f32,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_elem_mlx_reduce_sum_prod,
        .name = "qs_mlx_reduce_sum_prod.metal",
        .source = kg_elem_mlx_msl.qs_mlx_reduce_sum_prod,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_reduce_minmax,
        .name = "qs_mlx_reduce_minmax.metal",
        .source = kg_elem_mlx_msl.qs_mlx_reduce_minmax,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_mlx_reduce_bool,
        .name = "qs_mlx_reduce_bool.metal",
        .source = kg_elem_mlx_msl.qs_mlx_reduce_bool,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_conv_mlx,
        .name = "qs_mlx_conv.metal",
        .source = kg_ops_steel_msl.qs_mlx_conv,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_conv_mlx,
        .name = "qs_mlx_steel_conv.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_conv,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_steel_conv_general_mlx,
        .name = "qs_mlx_steel_conv_general.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_conv_general,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_quantize_mlx,
        .name = "qs_mlx_quantize.metal",
        .source = kg_ops_steel_msl.qs_mlx_quantize,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_fp_quantize_mlx,
        .name = "qs_mlx_fp_quantize.metal",
        .source = kg_ops_steel_msl.qs_mlx_fp_quantize,
        .modes = &.{ .mlx_safe, .mlx_stock },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_arange,
        .name = "qs_mlx_arange.metal",
        .source = kg_ops_steel_msl.qs_mlx_arange,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_binary_two,
        .name = "qs_mlx_binary_two.metal",
        .source = kg_ops_steel_msl.qs_mlx_binary_two,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_copy,
        .name = "qs_mlx_copy.metal",
        .source = kg_ops_steel_msl.qs_mlx_copy,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_cross_entropy,
        .name = "qs_mlx_cross_entropy.metal",
        .source = kg_ops_steel_msl.qs_mlx_cross_entropy,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_fft,
        .name = "qs_mlx_fft.metal",
        .source = kg_ops_steel_msl.qs_mlx_fft,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_gated_delta_update,
        .name = "qs_mlx_gated_delta_update.metal",
        .source = kg_ops_steel_msl.qs_mlx_gated_delta_update,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_gated_delta_update_nax,
        .name = "qs_mlx_gated_delta_update_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_gated_delta_update_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_gated_delta_update_nax_vjp,
        .name = "qs_mlx_gated_delta_update_nax_vjp.metal",
        .source = kg_ops_steel_msl.qs_mlx_gated_delta_update_nax_vjp,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_gated_delta_update_vjp,
        .name = "qs_mlx_gated_delta_update_vjp.metal",
        .source = kg_ops_steel_msl.qs_mlx_gated_delta_update_vjp,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_gather_mm_offsets,
        .name = "qs_mlx_gather_mm_offsets.metal",
        .source = kg_ops_steel_msl.qs_mlx_gather_mm_offsets,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_gemv_masked,
        .name = "qs_mlx_gemv_masked.metal",
        .source = kg_ops_steel_msl.qs_mlx_gemv_masked,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_logsumexp,
        .name = "qs_mlx_logsumexp.metal",
        .source = kg_ops_steel_msl.qs_mlx_logsumexp,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_random,
        .name = "qs_mlx_random.metal",
        .source = kg_ops_steel_msl.qs_mlx_random,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_scaled_dot_product_attention,
        .name = "qs_mlx_scaled_dot_product_attention.metal",
        .source = kg_ops_steel_msl.qs_mlx_scaled_dot_product_attention,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_scaled_dot_product_attention_vjp,
        .name = "qs_mlx_scaled_dot_product_attention_vjp.metal",
        .source = kg_ops_steel_msl.qs_mlx_scaled_dot_product_attention_vjp,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_scan,
        .name = "qs_mlx_scan.metal",
        .source = kg_ops_steel_msl.qs_mlx_scan,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_searchsorted,
        .name = "qs_mlx_searchsorted.metal",
        .source = kg_ops_steel_msl.qs_mlx_searchsorted,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_sort,
        .name = "qs_mlx_sort.metal",
        .source = kg_ops_steel_msl.qs_mlx_sort,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_steel_attention,
        .name = "qs_mlx_steel_attention.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_attention,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_steel_attention_nax,
        .name = "qs_mlx_steel_attention_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_attention_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_steel_conv_3d,
        .name = "qs_mlx_steel_conv_3d.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_conv_3d,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_steel_gemm_gather,
        .name = "qs_mlx_steel_gemm_gather.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_gather,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_steel_gemm_gather_nax,
        .name = "qs_mlx_steel_gemm_gather_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_gather_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_steel_gemm_masked,
        .name = "qs_mlx_steel_gemm_masked.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_masked,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_steel_gemm_segmented,
        .name = "qs_mlx_steel_gemm_segmented.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_segmented,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_steel_gemm_segmented_nax,
        .name = "qs_mlx_steel_gemm_segmented_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_steel_gemm_segmented_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_ternary,
        .name = "qs_mlx_ternary.metal",
        .source = kg_ops_steel_msl.qs_mlx_ternary,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_arg_reduce,
        .name = "qs_mlx_all_arg_reduce.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_arg_reduce,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_binary,
        .name = "qs_mlx_all_binary.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_binary,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_dot,
        .name = "qs_mlx_all_dot.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_dot,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_fp_quantized,
        .name = "qs_mlx_all_fp_quantized.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_fp_quantized,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_fp_quantized_nax,
        .name = "qs_mlx_all_fp_quantized_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_fp_quantized_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_all_gemv,
        .name = "qs_mlx_all_gemv.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_gemv,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_layer_norm,
        .name = "qs_mlx_all_layer_norm.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_layer_norm,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_quantized,
        .name = "qs_mlx_all_quantized.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_quantized,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_quantized_nax,
        .name = "qs_mlx_all_quantized_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_quantized_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_all_reduce,
        .name = "qs_mlx_all_reduce.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_reduce,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_rms_norm,
        .name = "qs_mlx_all_rms_norm.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_rms_norm,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_rope,
        .name = "qs_mlx_all_rope.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_rope,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_softmax,
        .name = "qs_mlx_all_softmax.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_softmax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_steel_gemm_fused,
        .name = "qs_mlx_all_steel_gemm_fused.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_steel_gemm_fused,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_steel_gemm_fused_nax,
        .name = "qs_mlx_all_steel_gemm_fused_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_steel_gemm_fused_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_all_steel_gemm_splitk,
        .name = "qs_mlx_all_steel_gemm_splitk.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_steel_gemm_splitk,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_steel_gemm_splitk_nax,
        .name = "qs_mlx_all_steel_gemm_splitk_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_steel_gemm_splitk_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_all_steel_gemm_thin_nax,
        .name = "qs_mlx_all_steel_gemm_thin_nax.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_steel_gemm_thin_nax,
        .modes = &.{.mlx_stock},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_ops_mlx_all_unary,
        .name = "qs_mlx_all_unary.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_unary,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_mlx_all_fence,
        .name = "qs_mlx_all_fence.metal",
        .source = kg_ops_steel_msl.qs_mlx_all_fence,
        .modes = &.{.mlx_stock},
        .metal_std = .metal3_2,
    },
};

pub fn fusionMathMode(m: kg_fusion_msl.MathMode) MathMode {
    return switch (m) {
        .fast => .fast,
        .precise => .precise,
        .mlx_safe => .mlx_safe,
    };
}

fn fusionMetalStd(s: kg_fusion_msl.MetalStd) MetalStd {
    return switch (s) {
        .metal3_2 => .metal3_2,
        .metal4_0 => .metal4_0,
    };
}

fn fusionModesSlice(comptime src_modes: []const kg_fusion_msl.MathMode) []const MathMode {
    comptime {
        var arr: [src_modes.len]MathMode = undefined;
        for (src_modes, 0..) |m, i| {
            arr[i] = fusionMathMode(m);
        }
        const final = arr;
        return &final;
    }
}

pub const generated_fusion_unit_count: usize = kg_fusion_msl.units.len;

/// Single authoritative table of ALL Metal compilation units — static kernel groups AND
/// generated fusion units (`qs-fusion-gen --device-msl`, #851). No second list exists:
/// both `scripts/qs_aot.zig` (AOT precompile) and runtime `expectsPrecompiled` consume this table.
pub const units: [static_units.len + kg_fusion_msl.units.len]Unit = blk: {
    @setEvalBranchQuota(2_000_000);
    var all: [static_units.len + kg_fusion_msl.units.len]Unit = undefined;
    for (static_units, 0..) |u, i| {
        all[i] = u;
    }
    for (kg_fusion_msl.units, 0..) |fu, i| {
        all[static_units.len + i] = .{
            .id = null,
            .name = fu.name,
            .fn_name = fu.fn_name,
            .source = fu.source,
            .modes = fusionModesSlice(fu.modes),
            .metal_std = fusionMetalStd(fu.metal_std),
            .aot = .precompiled,
            .is_generated = true,
        };
    }
    break :blk all;
};

/// Single authoritative list of Metal/kernel source file suffixes owned by `metal_units`.
/// `zigcheck` rule `MU-1` imports this list directly so non-Metal `@embedFile` targets
/// (such as `.tsv`, `.cu`, `.md`) pass without allow rows and no second suffix list exists.
pub const METAL_SOURCE_SUFFIXES = [_][]const u8{
    ".metal",
    ".qk.hpp",
    ".qkh.hpp",
    ".h",
};

comptime {
    @setEvalBranchQuota(2_000_000);
    for (units, 0..) |u, idx| {
        if (u.modes.len == 0) @compileError("metal_units: unit '" ++ u.name ++ "' has empty modes list");
        var matched = false;
        for (METAL_SOURCE_SUFFIXES) |suf| {
            if (std.mem.endsWith(u8, u.name, suf)) {
                matched = true;
                break;
            }
        }
        if (!matched) @compileError("metal_units: unit '" ++ u.name ++ "' suffix missing from METAL_SOURCE_SUFFIXES");
        for (units[0..idx]) |prev| {
            if (std.mem.eql(u8, prev.name, u.name)) {
                @compileError("metal_units: duplicate unit name '" ++ u.name ++ "'");
            }
        }
    }
}

pub fn get(id: UnitId) Unit {
    for (static_units) |u| {
        if (u.id == id) return u;
    }
    unreachable;
}

/// Primary (safe/default) math mode declared for `id` in `static_units`.
pub fn primaryMode(id: UnitId) MathMode {
    return get(id).modes[0];
}

/// Single-owner lookup from a `quickgroup-elem` kernel entry name to its `metal_units.Unit`
/// (carrying both assembled MSL source and declared math mode).
pub fn elemUnitFor(fn_name: []const u8) ?Unit {
    const src = kg_elem.sourceFor(fn_name) orelse return null;
    for ([_]UnitId{
        .kg_elem_unary_binary,
        .kg_elem_movement,
        .kg_elem_reduce_tile,
        .kg_elem_index_sort_quant,
        .kg_elem_nn_sdpa,
    }) |id| {
        const u = get(id);
        if (u.source.ptr == src.ptr and u.source.len == src.len) return u;
    }
    return null;
}

pub fn expectedStaticPrecompiledEntryCount() usize {
    var total: usize = 0;
    for (static_units) |u| {
        if (u.aot == .precompiled) {
            total += u.modes.len;
        }
    }
    return total;
}

pub fn expectedGeneratedPrecompiledEntryCount() usize {
    var total: usize = 0;
    for (units) |u| {
        if (u.is_generated and u.aot == .precompiled) {
            total += u.modes.len;
        }
    }
    return total;
}

pub fn expectedPrecompiledEntryCount() usize {
    var total: usize = 0;
    for (units) |u| {
        if (u.aot == .precompiled) {
            total += u.modes.len;
        }
    }
    return total;
}

pub fn sourceSha256(src: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(src, &digest, .{});
    return digest;
}

pub fn unitSupportsMode(u: Unit, mode: MathMode) bool {
    for (u.modes) |m| {
        if (m == mode) return true;
    }
    return false;
}

/// Looks up the declared `MetalStd` for a cataloged unit matching `source` (pointer+len fast
/// path first, then exact byte match). Returns `null` for undeclared custom kernels, which
/// continue to compile at the device's observed language version.
pub fn declaredMetalStd(source: []const u8) ?MetalStd {
    for (units) |u| {
        if (source.len == u.source.len) {
            if (source.ptr == u.source.ptr or std.mem.eql(u8, source, u.source)) {
                return u.metal_std;
            }
        }
    }
    return null;
}

/// Returns the exact declared `MTLLanguageVersion` for a cataloged unit matching `source`,
/// or `null` for undeclared custom kernels.
pub fn declaredLangVer(source: []const u8) ?u32 {
    return if (declaredMetalStd(source)) |ms| ms.langVer() else null;
}

/// Returns true iff `source` matches a `.precompiled` unit (static or generated fusion) in `units`
/// that declares `mode`. Checks pointer+length fast path first (covers all `.rodata` slices), then
/// exact byte match (covers runtime-assembled copies such as `assembleFormatsMsl` / `assembleSmokeMsl`).
pub fn expectsPrecompiled(source: []const u8, mode: MathMode) bool {
    for (units) |u| {
        if (u.aot != .precompiled) continue;
        if (source.len == u.source.len) {
            if (source.ptr == u.source.ptr or std.mem.eql(u8, source, u.source)) {
                return unitSupportsMode(u, mode);
            }
        }
    }
    return false;
}

/// Returns true iff `mode` is declared in `unit.modes` for `id`.
pub fn supportsMode(id: UnitId, mode: MathMode) bool {
    return unitSupportsMode(get(id), mode);
}
