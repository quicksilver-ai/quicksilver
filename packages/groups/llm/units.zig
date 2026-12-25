// SPDX-License-Identifier: Apache-2.0
//! Single-owner composable kernel unit header list for `quickgroup-llm`.

pub const KERNEL_UNITS = [_][]const u8{
    "llm_core.qkh.hpp",
    "llm_transcendental_core.qkh.hpp",
};
