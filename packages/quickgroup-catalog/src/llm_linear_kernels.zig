// SPDX-License-Identifier: Apache-2.0
//! Zero-import manifest of generated KGDAG linear kernels dispatched by
//! `packages/quickllm/src/llm_linear.zig` (`quickllm.llm.Step.linear`). Imported directly by both
//! `build.zig` and `packages/quickgroup-catalog/src/metal_units.zig`.

pub const USED_KERNELS = [_][:0]const u8{
    "qs_fus__nax_bf16_gemm_nt_residual_bf16",
    "qs_fus__nax_bf16_narrow_nt_residual_bf16",
    "qs_fus__nax_bf16_gemm_nt_bias_bf16",
    "qs_fus__nax_bf16_gemm_q4_g64_residual_bf16",
    "qs_fus__nax_bf16_gemm_q4_g64_silu_bf16",
    "qs_fus__nax_bf16_narrow_q4_g64_silu_bf16",
    "qs_fus__nax_gemm_i8_b256f_bf16",
    "qs_fus__nax_int8_gemm_b256f_bias_bf16",
    "qs_fus__nax_w8a16_b256f_bf16",
    "qs_fus__nax_int8_gemm_hint4l_g16_bf16",
    "qs_fus__nax_int8_gemm_hint4l_g16_residual_bf16",
    "qs_fus__nax_int8_gemv_hint4l_g16_m1_bf16",
    "qs_fus__nax_int8_gemv_hint4l_g16_m1_residual_bf16",
};
