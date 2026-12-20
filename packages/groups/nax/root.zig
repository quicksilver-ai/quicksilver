// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-nax` — Single-owner Metal 4.0 NAX (Apple Silicon MPP) kernel group.
//!
//! Sources are migrated verbatim from `src/metal/` so Metal 4.0 AIR, function attributes,
//! `!air.kernel` metadata, and AOT precompiled metallibs remain bit-for-bit identical.

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");

pub const NAX_OPS_MSL: []const u8 = @embedFile("kernels/qs_nax_ops.metal");
pub const GEMM_COMMON_MSL: []const u8 = @embedFile("kernels/qs_mlx_nax_gemm.metal");
pub const GEMM_THIN_MSL: []const u8 = @embedFile("kernels/qs_mlx_nax_gemm_thin.metal");
pub const GEMM_SPLITK_MSL: []const u8 = @embedFile("kernels/qs_mlx_nax_gemm_splitk.metal");
pub const GEMM_FUSED_MSL: []const u8 = @embedFile("kernels/qs_mlx_nax_gemm_fused.metal");
pub const SDPA_MSL: []const u8 = @embedFile("kernels/qs_mlx_nax_sdpa.metal");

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
