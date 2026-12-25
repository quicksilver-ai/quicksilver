// SPDX-License-Identifier: Apache-2.0
//! Single-owner composable `.qkh.hpp` kernel unit header list for `quickgroup-attn`.

pub const KERNEL_UNITS = [_][]const u8{
    "shared/pr2_kv_append_core.qkh.hpp",
    "shared/pr3b_qsa_tail_commit_core.qkh.hpp",
};
