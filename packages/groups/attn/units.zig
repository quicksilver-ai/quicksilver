// SPDX-License-Identifier: Apache-2.0
//! Single-owner composable `.qkh.hpp` kernel unit header list for `quickgroup-attn`.
//! Shared tile and hook headers are listed first so the generated `attn_all_units.h` umbrella
//! header includes them before every BF16 and INT8 core unit.

pub const KERNEL_UNITS = [_][]const u8{
    "shared/attn_tiles.qkh.hpp",
    "shared/attn_score_hooks.qkh.hpp",
    "shared/attn_merge_core.qkh.hpp",
    "shared/pr2_kv_append_core.qkh.hpp",
    "shared/pr3b_qsa_tail_commit_core.qkh.hpp",
    "bf16/attn_dense_nax_bf16_core.qkh.hpp",
    "bf16/attn_lane_bf16_core.qkh.hpp",
    "bf16/attn_qkv_packed_bf16_core.qkh.hpp",
    "bf16/attn_sparse_block_batch_bf16_core.qkh.hpp",
    "int8/attn_dense_nax_256q8_core.qkh.hpp",
    "int8/attn_int8_quant_core.qkh.hpp",
    "int8/attn_int8_vprep_core.qkh.hpp",
    "int8/attn_flash_int8_d128_core.qkh.hpp",
};
