// SPDX-License-Identifier: Apache-2.0
//! Single-owner kernel unit header list for `quickgroup-nax-int8`.

pub const KERNEL_UNITS = [_][]const u8{
    "nax_int8_k_fold_hooks.qkh.hpp",
    "nax_int8_hint_loaders.qkh.hpp",
    "nax_int8_mxfp4_loader.qkh.hpp",
    "nax_int8_q80_loader.qkh.hpp",
    "nax_int8_epilogues.qkh.hpp",
    "nax_int8_matmul_core.qkh.hpp",
    "nax_int8_moe_core.qkh.hpp",
    "nax_int8_gemv_core.qkh.hpp",
};
