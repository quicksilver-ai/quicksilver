// SPDX-License-Identifier: Apache-2.0
//! Zero-import manifest of generated KGDAG `quickgroup-llm` and `quickgroup-elem`
//! kernels dispatched by `src/llm.zig`. Imported directly by `build.zig`
//! (for `--only-file` subset generation) and by `src/metal_units.zig` through
//! `quickgroup_llm` (`metal_units.findDeclared`).

pub const LLM_CORE = [_][:0]const u8{
    "qs_fus__llm_greedy_argmax_bf16",
    "qs_fus__llm_greedy_argmax_f32",
    "qs_fus__llm_gdn_step_bf16",
    "qs_fus__llm_combine_bf16",
};

pub const LLM_TRANSCENDENTAL = [_][:0]const u8{
    "qs_fus__llm_fused_gate_up_bf16",
    "qs_fus__llm_moe_route_topk_bf16",
    "qs_fus__llm_moe_route_topk_bf16_out_bf16",
    "qs_fus__llm_rope_positions_bf16",
    "qs_fus__llm_rope_positions_f32",
    "qs_fus__llm_dense_gqa_attn_bf16",
    "qs_fus__llm_rmsnorm_residual_bf16",
};

pub const ELEM_GATHER = [_][:0]const u8{
    "qs_fus__elem_gather_mm_bf16",
    "qs_fus__elem_gather_qmm_affine_bf16",
};

pub const USED_KERNELS = LLM_CORE ++ LLM_TRANSCENDENTAL ++ ELEM_GATHER;
