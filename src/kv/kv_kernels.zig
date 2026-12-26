// SPDX-License-Identifier: Apache-2.0
//! Zero-import manifest of generated KGDAG `quickgroup-llm` KV-cache kernels
//! dispatched by `src/kv/kernels.zig`. Imported directly by both `build.zig`
//! (for `--only-file` subset generation) and `src/kv/kernels.zig` (`metal_units.findDeclared`).

pub const KV_CORE = [_][:0]const u8{
    "qs_fus__llm_kv_cow_copy_bf16",
    "qs_fus__llm_paged_kv_append_bf16",
};

pub const KV_TRANSCENDENTAL = [_][:0]const u8{
    "qs_fus__llm_rope_paged_kv_bf16",
    "qs_fus__llm_paged_gqa_attn_bf16",
};

pub const USED_KERNELS = KV_CORE ++ KV_TRANSCENDENTAL;
