// SPDX-License-Identifier: Apache-2.0
//! Single-owner kernel unit header list for `quickgroup-fusion`.

pub const KERNEL_UNITS = [_][]const u8{
    "map_core.qkh.hpp",
    "rope_core.qkh.hpp",
    "smoke_bf16_hooks.qkh.hpp",
    "drf04_hooks.qkh.hpp",
    "fwht256_core.qkh.hpp",
    "head_norm_rope_core.qkh.hpp",
    "x1_x5_extensions.qkh.hpp",
    "x8_x17_extensions.qkh.hpp",
    "mlx_compiled_cores.qkh.hpp",
    "mlx_compiled_hooks.qkh.hpp",
    "mlx_q4_pair_hooks.qkh.hpp",
    "mlx_qmm_pair_nax_core.qkh.hpp",
    "mlx_qmv_pair_core.qkh.hpp",
};
