// SPDX-License-Identifier: Apache-2.0
//! Single-owner kernel unit header list for `quickgroup-fusion`.

pub const KERNEL_UNITS = [_][]const u8{
    "map_core.qkh.hpp",
    "rope_core.qkh.hpp",
    "smoke_bf16_hooks.qkh.hpp",
    "drf04_hooks.qkh.hpp",
    "fwht256_core.qkh.hpp",
    "row_quant_core.qkh.hpp",
    "head_norm_rope_core.qkh.hpp",
    "drf07_hooks.qkh.hpp",
    "pr2_hint4l_unpack_core.qkh.hpp",
    "pr2_block_quant_core.qkh.hpp",
    "pr2_sampling_cores.qkh.hpp",
    "pr3a_hint8_gemv_core.qkh.hpp",
    "pr3a_moe_stage1_core.qkh.hpp",
    "pr3a_hint4l_moe_core.qkh.hpp",
    "pr3b_moe_router_core.qkh.hpp",
    "x1_x5_extensions.qkh.hpp",
    "x8_x17_extensions.qkh.hpp",
    "wave2_elem_hooks.qkh.hpp",
    "wave2_strided_layout_core.qkh.hpp",
    "wave2_row_norm_quant_core.qkh.hpp",
    "wave2_rope_split_core.qkh.hpp",
    "wave2_moe_router_scatter_core.qkh.hpp",
    "wave2_seq_pool_conv_attn_core.qkh.hpp",
    "wave2_table_lookup_gate_core.qkh.hpp",
};
