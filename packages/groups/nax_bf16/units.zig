// SPDX-License-Identifier: Apache-2.0
//! Single-owner kernel unit header list for `quickgroup-nax-bf16`.

pub const KERNEL_UNITS = [_][]const u8{
    "nax_bf16_matmul_core.qkh.hpp",
    "nax_bf16_mlx_affine_loaders.qkh.hpp",
    "nax_bf16_epilogues.qkh.hpp",
    "nax_bf16_formats_loaders.qkh.hpp",
    "nax_bf16_fp8_block128_loader.qkh.hpp",
    "nax_bf16_narrow_core.qkh.hpp",
    "nax_bf16_moe_core.qkh.hpp",
};
