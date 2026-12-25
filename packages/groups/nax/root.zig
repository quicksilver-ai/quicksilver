// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-nax` — Single-owner Metal 4.0 NAX (Apple Silicon MPP) kernel group.
//!
//! Sources are migrated verbatim from `src/metal/` so Metal 4.0 AIR, function attributes,
//! `!air.kernel` metadata, and AOT precompiled metallibs remain bit-for-bit identical.

const common_header = @import("quickgroup_common_header");

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");

pub const shared_abi = common_header.shared_abi;
pub const QsGemmParams = shared_abi.QsGemmParams;
pub const gemm_abi = @import("qs_nax_gemm_abi.zig");
pub const qmm_abi = @import("qs_nax_qmm_abi.zig");
pub const sdpa_abi = @import("qs_nax_sdpa_abi.zig");
pub const mxfp_abi = @import("qs_mxfp_abi.zig");

pub const NAX_OPS_SOURCE: []const u8 = @embedFile("kernels/qs_nax_ops.metal");
pub const NAX_OPS_MSL: []const u8 = common_header.assembleStaticMslWithPrelude(
    common_header.QS_KERNEL_HEADER,
    shared_abi.MSL_HEADER,
    NAX_OPS_SOURCE,
);
pub const GEMM_COMMON_SOURCE: []const u8 = @embedFile("kernels/qs_mlx_nax_gemm.metal");
pub const GEMM_COMMON_MSL: []const u8 = common_header.insertAfterMarker(
    GEMM_COMMON_SOURCE,
    "namespace qs_mlx_steel {",
    gemm_abi.COMMON_MSL_HEADER,
);
pub const GEMM_THIN_SOURCE: []const u8 = @embedFile("kernels/qs_mlx_nax_gemm_thin.metal");
pub const GEMM_THIN_MSL: []const u8 = common_header.insertAfterMarker(
    GEMM_THIN_SOURCE,
    "using namespace metal;",
    gemm_abi.THIN_MSL_HEADER,
);
pub const SPLITK_ACCUM_SOURCE: []const u8 = @embedFile("kernels/qs_mlx_nax_splitk_accum.metal");
pub const SPLITK_ACCUM_MSL: []const u8 = common_header.assembleStaticMslWithPrelude(
    common_header.QS_KERNEL_HEADER,
    gemm_abi.SPLITK_ACCUM_MSL_HEADER,
    SPLITK_ACCUM_SOURCE,
);
pub const GEMM_SPLITK_MSL: []const u8 = @embedFile("kernels/qs_mlx_nax_gemm_splitk.metal");
pub const GEMM_FUSED_MSL: []const u8 = @embedFile("kernels/qs_mlx_nax_gemm_fused.metal");
pub const SDPA_SOURCE: []const u8 = @embedFile("kernels/qs_mlx_nax_sdpa.metal");
pub const SDPA_MSL: []const u8 = common_header.insertAfterMarker(
    SDPA_SOURCE,
    "namespace qs_mlx_attn {",
    sdpa_abi.MSL_HEADER,
);
pub const QMM_SOURCE: []const u8 = @embedFile("kernels/qs_mlx_nax_qmm.metal");
pub const QMM_MSL: []const u8 = common_header.insertAfterMarker(
    QMM_SOURCE,
    "using namespace metal;",
    qmm_abi.MSL_HEADER,
);
pub const MXFP_SOURCE: []const u8 = @embedFile("kernels/qs_mxfp.metal");
pub const MXFP_MSL: []const u8 = common_header.assembleStaticMslWithPrelude(
    common_header.QS_KERNEL_HEADER,
    mxfp_abi.MSL_HEADER,
    MXFP_SOURCE,
);

pub const NAX_OPS_ENTRIES = [_][:0]const u8{
    "qs_bf16_gemm_nt_nax",
    "qs_q4_g64_gemm_nax_bf16",
    "qs_q4_g64_gemm_nax_smallm_bf16",
    "qs_bf16_gemm_nn_nax",
    "qs_q4_g64_mlx_qmv_nax_bf16",
    "qs_q4_g64_mlx_qmv_nax_m8_bf16",
};

pub const GEMM_THIN_ENTRIES = [_][:0]const u8{
    "qs_mlx_gemm_thin_nax_nn_sn1_bf16",
    "qs_mlx_gemm_thin_nax_nt_sn1_bf16",
    "qs_mlx_gemm_thin_nax_nn_sn2_bf16",
    "qs_mlx_gemm_thin_nax_nt_sn2_bf16",
    "qs_mlx_gemm_thin_nax_nn_sn1_ank_bf16",
    "qs_mlx_gemm_thin_nax_nt_sn1_ank_bf16",
    "qs_mlx_gemm_thin_nax_nn_sn2_ank_bf16",
    "qs_mlx_gemm_thin_nax_nt_sn2_ank_bf16",
};

pub const SDPA_ENTRIES = [_][:0]const u8{
    "qs_mlx_attn_nax_dsplit_bf16_d256",
    "qs_mlx_attn_nax_bf16_d128",
    "qs_mlx_attn_nax_bf16_d64",
    "qs_mlx_attn_split_nax_bf16_d256",
    "qs_mlx_attn_split_nax_bf16_d128",
    "qs_mlx_attn_split_nax_bf16_d64",
    "qs_mlx_sdpa_split_reduce_bf16_d256",
    "qs_mlx_sdpa_split_reduce_bf16_d128",
    "qs_mlx_sdpa_split_reduce_bf16_d64",
};

pub const QMM_ENTRIES = [_][:0]const u8{
    "qs_mlx_bf16_copy",
    "qs_mlx_qmm_splitk_accum_bf16_f32",
    "qs_q2_g64_mlx_qmv_fast_bf16",
    "qs_q4_g64_mlx_qmv_fast_bf16",
    "qs_q4_g64_mlx_quantize_rows_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv2_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv3_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv4_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv5_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv6_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv7_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv8_bf16",
    "qs_q4_g64_mlx_qmv_wide_u32_nv8_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv2_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv3_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv4_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv5_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv6_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv7_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv8_bf16",
    "qs_q2_g64_mlx_qmv_wide_u16_nv8_bf16",
    "qs_q4_g64_mlx_qmv_general_bf16",
    "qs_q2_g64_mlx_qmv_general_bf16",
    "qs_q4_g64_mlx_qmv_quad_d64_bf16",
    "qs_q4_g64_mlx_qmv_quad_d128_bf16",
    "qs_q2_g64_mlx_qmv_quad_d64_bf16",
    "qs_q2_g64_mlx_qmv_quad_d128_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_staged_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_staged_splitk_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_staged_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_staged_splitk_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16",
    "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
    "qs_q4_g64_mlx_qmm_t_int_nax_bm128_bf16",
    "qs_q4_g64_mlx_qmm_t_int_nax_splitk_bf16",
};

pub const MXFP_ENTRIES = [_][:0]const u8{
    "qs_mxfp8_qmv",
    "qs_mxfp4_qmv",
    "qs_nvfp4_qmv",
    "qs_affine_qmv_row_inv",
    "qs_gather_qmm_mxfp4",
    "qs_gather_qmm_mxfp8",
    "qs_gather_qmm_nvfp4",
    "qs_gemm_nt_widen_fallback",
    "qs_mxfp8_qmm_nax",
    "qs_mxfp8_qmm_nax_128x64_bk64_8sg",
    "qs_mxfp8_qmm_nax_64x128",
    "qs_mxfp4_qmm_nax",
    "qs_nvfp4_qmm_nax",
    "qs_gemm_nt_widen",
    "qs_gemm_nt_widen_f16",
    "qs_gemm_nt_widen_f32",
    "qs_gemm_nt_widen_mixed",
};
