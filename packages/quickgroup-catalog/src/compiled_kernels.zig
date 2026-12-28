// SPDX-License-Identifier: Apache-2.0
//! Zero-import manifest of prebuilt `mlx_*` KGDAG fusions dispatched by
//! `packages/quickmlx/src/kgdag_compiled.zig` and `packages/quickmlx/src/stock_fused_qmm.zig`
//! when `-Dexport-mlx-abi=true`.
//!
//! Imported directly by both `build.zig` and `packages/quickgroup-catalog/src/metal_units.zig`.
//! Plain builds (`-Dexport-mlx-abi=false`) omit this set completely.
//!
//! Every entry here is justified by live model dispatch counts on Qwen4 35B,
//! Muse Glimmer 30B, and Inkling 2 Mini plus batch/1M-context reachability:
//! - 8 empirically dispatched compiled/GDN fusions (bf16):
//!   swiglu_{vv,vvn,g}, silu_{v,vn}, hc_act_{v,vn}, gdn_g_beta_bf16_bf16.
//! - 2 4-bit matmul pair + SwiGLU fusions (bf16) hit by Muse Glimmer's b=4, gs=64
//!   bf16 MLP layers (`affine_qmm_t_nax` + `affine_qmv_fast` paired with SwiGLU).
//! - 3 batch/strided/split reachability variants (bf16): strided `silu_g`, strided
//!   `hc_act_g`, and 1-output `gdn_g_bf16_bf16`.
//!
//! Any other `mlx_*` chain/dtype/layout compiles on demand via `compile_kernel.zig`
//! at most once per key (`PipelineCache` single-flight; ~115 ms cold, ~0.4 ms warm
//! restart via the OS shader cache).

pub const COMPILED_ELEM_KERNELS = [_][:0]const u8{
    // 8 empirically dispatched across Qwen4 35B, Muse Glimmer 30B, and Inkling 2 Mini
    "qs_fus__mlx_b2_swiglu_g_bf16",
    "qs_fus__mlx_b2_swiglu_vv_bf16",
    "qs_fus__mlx_b2_swiglu_vvn_bf16",
    "qs_fus__mlx_gdn_g_beta_bf16_bf16",
    "qs_fus__mlx_u1_hc_act_v_bf16",
    "qs_fus__mlx_u1_hc_act_vn_bf16",
    "qs_fus__mlx_u1_silu_v_bf16",
    "qs_fus__mlx_u1_silu_vn_bf16",
    // 3 batch/strided/split reachability variants for B > 1 and contexts up to 1M (all bf16)
    "qs_fus__mlx_u1_silu_g_bf16",
    "qs_fus__mlx_u1_hc_act_g_bf16",
    "qs_fus__mlx_gdn_g_bf16_bf16",
};

pub const Q4_SWIGLU_KERNELS = [_][:0]const u8{
    // 2 4-bit matmul pair + SwiGLU kernels hit by Muse Glimmer (b=4, gs=64, bf16)
    "qs_fus__mlx_q4_swiglu_nax_bf16",
    "qs_fus__mlx_q4_swiglu_qmv_bf16",
};

pub const USED_KERNELS = COMPILED_ELEM_KERNELS ++ Q4_SWIGLU_KERNELS;

fn strEql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        if (ca != cb) return false;
    }
    return true;
}

/// Returns true iff `fn_name` is in the declared prebuilt `mlx_*` subset (usable at comptime or runtime).
pub fn isDeclared(fn_name: []const u8) bool {
    for (USED_KERNELS) |name| {
        if (strEql(name, fn_name)) return true;
    }
    return false;
}
