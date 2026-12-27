// SPDX-License-Identifier: Apache-2.0
//! Zero-import manifest of generated KGDAG kernels dispatched by `src/mlx_nax_qmm.zig`.
//! Imported directly by `build.zig`, and by the `metal_units` table through `quickgroup_ops`.

pub const USED_KERNELS = [_][:0]const u8{
    "qs_fus__nax_q4_g64_mlx_qmv_nax_bf16",
    "qs_fus__nax_q4_g64_mlx_qmv_nax_m8_bf16",
};
