// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-rdna-recurrent` — Native AMD RDNA assembly recurrent / Gated DeltaNet kernels
//! (`pf_gdn_scan`, #207).
//!
//! Covers `gfx1151` (Strix Halo, RDNA 3.5) and `gfx1201` (RDNA 4; 63fd4bb decode/MTP kernels
//! verified on live R9700 hardware via `scripts/run-rdna-plasm63-gfx1201-parity.sh`; legacy `03a86340`
//! prefill kernels build-and-inspect only).

const std = @import("std");
const common_header = @import("quickgroup_common_header");
const common = @import("quickgroup_common");

pub const hsaco = common.hsaco_validator;
pub const tt = common.transcendental_table;
pub const UnaryOracle = tt.UnaryOracle;

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const ASM_CONTRACTS_MANIFEST: []const u8 = @embedFile("asm_contracts.tsv");
pub const PROVENANCE_MANIFEST: []const u8 = @embedFile("PROVENANCE.tsv");
pub const NOTICE_TEXT: []const u8 = @embedFile("NOTICE");

pub const PF_GDN_SCAN_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_gdn_scan.s");
pub const PF_GDN_SCAN_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/pf_gdn_scan.s");
pub const PF_GDN_SCAN_HF_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_gdn_scan_hf.s");
pub const PF_GDN_SCAN_HF_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/pf_gdn_scan_hf.s");
pub const K_DELTA128_B8_FAST_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_delta128_b8_fast.s");
pub const K_DELTA128_B8_FAST_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_delta128_b8_fast.s");
pub const K_DELTA128_B8_FAST_HF_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_delta128_b8_fast_hf.s");
pub const K_DELTA128_B8_FAST_HF_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_delta128_b8_fast_hf.s");
pub const K_DELTA128_B4_FAST_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_delta128_b4_fast.s");
pub const K_DELTA128_B4_FAST_HF_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_delta128_b4_fast_hf.s");
pub const K_DELTA128_B4_FAST_HF_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_delta128_b4_fast_hf.s");
pub const K_DELTA128_B8_SPARSE_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_delta128_b8_sparse.s");
pub const K_DELTA128_B8_SPARSE_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_delta128_b8_sparse.s");
pub const K_DELTA128_CB_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_delta128_cb.s");
pub const K_DELTA128_CB_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_delta128_cb.s");
pub const K_DELTA128_CB_HF_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_delta128_cb_hf.s");
pub const K_DELTA128_CB_HF_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_delta128_cb_hf.s");

// Modern ROCm/plasm 63fd4bb Wave 1B fused prefill recurrent / HC / PLE auxiliary kernels.
pub const PF_GDN_SCAN_H_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_gdn_scan_h.s");
pub const PF_CONV_C_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_conv_c.s");
pub const PF_HC_CN_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_hc_cn.s");
pub const PF_HC_SILU_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_hc_silu.s");
pub const PF_MISC_PLE_GATE_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_misc_ple_gate.s");
pub const PF_MISC_PLE_CONV_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_misc_ple_conv.s");
pub const PF_MISC_ROWDOT_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_misc_rowdot.s");
pub const PF_MISC_ROWCOPY_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_misc_rowcopy.s");
pub const PF_CONV_C_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/pf_conv_c.s");
pub const PF_MISC_PLE_GATE_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/pf_misc_ple_gate.s");
pub const PF_MISC_PLE_CONV_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/pf_misc_ple_conv.s");
pub const PF_MISC_ROWDOT_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/pf_misc_rowdot.s");
pub const PF_MISC_ROWCOPY_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/pf_misc_rowcopy.s");
// Modern ROCm/plasm 63fd4bb Wave 2A fused decode HC combine + grouped RMSNorm + Q8_1 (gfx1151).
pub const K_DEC_HC_COMB_NORM_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_dec_hc_comb_norm.s");
// Modern ROCm/plasm 63fd4bb Wave 2B MTP eh_proj input packer (gfx1151).
pub const PF_MISC_MTP_PACK_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_misc_mtp_pack.s");
pub const K_DEC_HC_NORM_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_dec_hc_norm.s");
// Modern ROCm/plasm 63fd4bb R9700 (gfx1201) decode/MTP recurrent & HC kernels.
// IMPORTANT (4-row contract): `k_delta128_b4_fast` ALWAYS processes 4 consecutive token rows and
// writes 4 state checkpoints (`out[0..3]` and `s_ckpt[0..3]`) regardless of active `B <= 4`;
// callers MUST size input, output, and checkpoint buffers for at least 4 rows.
pub const K_DELTA128_B4_FAST_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_delta128_b4_fast.s");
pub const K_HC_COMB_NORM_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_hc_comb_norm.s");
pub const K_HC_NORM_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/k_hc_norm.s");
pub const PF_MISC_MTP_PACK_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/pf_misc_mtp_pack.s");

pub const PIN_PLASM_PR104: []const u8 = "03a86340fd07f29eeaeb0d4f21139b60143998b2";
pub const PIN_PLASM_63FD4BB: []const u8 = "63fd4bb1407148209e4ceb8939e872fa95b6218f";

/// 96-byte kernarg ABI for `pf_gdn_scan_h` (fused conv4 + SiLU + GDN scan + norm + sigmoid(z) + Q8_1).
pub const PfGdnScanHKernarg = extern struct {
    out_q8_ptr: u64,
    qkvz_ptr: u64,
    z_ptr: u64,
    ba_ptr: u64,
    state_ptr: u64,
    dt_bias_ptr: u64,
    ssm_a_ptr: u64,
    ssm_norm_ptr: u64,
    n_tok: u32,
    pad: u32 = 0,
    conv_state_ptr: u64,
    conv_w_ptr: u64,
    qk_scratch_ptr: u64,
};

/// 40-byte kernarg ABI for `pf_conv_c` (mode 0: f32 conv+SiLU; mode 1: f32 state carry; mode 2: f16 QKVZ state carry).
pub const PfConvCKernarg = extern struct {
    dst_ptr: u64,
    src_ptr: u64,
    conv_state_ptr: u64,
    conv_w_ptr: u64,
    n_tok: u32,
    mode: u32,
};

/// 96-byte kernarg ABI for `pf_hc_cn` (fused MoE combine Ypair F16 + shexp gate + HC combine + grouped RMSNorm -> Q8_1 + rstd).
pub const PfHcCnKernarg = extern struct {
    res_ptr: u64,
    block_out_ptr: u64,
    inj_ptr: u64,
    shexp_ptr: u64,
    sgate_ptr: u64,
    norm_w_ptr: u64,
    out_xn_ptr: u64,
    out_q8_ptr: u64,
    out_rstd_ptr: u64,
    inj_stride_bytes: u32,
    pad: u32 = 0,
    ypair_ptr: u64,
    tok_slot_ptr: u64,
};

/// 24-byte kernarg ABI for `pf_hc_silu` (SiLU + Q8_1 quantize of hc_dn rows).
pub const PfHcSiluKernarg = extern struct {
    out_q8_ptr: u64,
    in_ptr: u64,
    in_stride_bytes: u32,
    pad: u32 = 0,
};

/// 64-byte kernarg ABI for `k_dec_hc_comb_norm` (`ROCm/plasm` `63fd4bb`, `gfx1151`, `eps = 1e-6f`).
/// Computes in-place `res_hc[t,c] += (block_out[t] [+ sig(shexp_gate[t]) * shexp_out[t]]) * 2*sig(0.25*inject[t,c])`,
/// then `out_xn[t,c] = res_hc[t,c] * norm_w[c] * rsqrt(mean(res_hc[t,c]^2) + 1e-6)` and Q8_1 `out_xn_q8`.
pub const DecHcCombNormKernarg = extern struct {
    res_hc_ptr: u64,
    block_out_ptr: u64,
    inject_ptr: u64,
    shexp_out_ptr: u64,
    shexp_gate_ptr: u64,
    next_norm_w_ptr: u64,
    out_xn_ptr: u64,
    out_xn_q8_ptr: u64,
};

/// 24-byte kernarg ABI for `pf_misc_mtp_pack` (`ROCm/plasm` `63fd4bb`, `gfx1151`):
/// packs `eh[t*4 + c] = [e_q8(t) (2560 B) | h_q8(t, c) (2560 B)]` for `blk.40` MTP `eh_proj`.
pub const PfMiscMtpPackKernarg = extern struct {
    eh_ptr: u64,
    e_q8_ptr: u64,
    h_q8_ptr: u64,
};

comptime {
    if (@sizeOf(PfGdnScanHKernarg) != 96) @compileError("PfGdnScanHKernarg must be 96 bytes");
    if (@sizeOf(PfConvCKernarg) != 40) @compileError("PfConvCKernarg must be 40 bytes");
    if (@sizeOf(PfHcCnKernarg) != 96) @compileError("PfHcCnKernarg must be 96 bytes");
    if (@sizeOf(PfHcSiluKernarg) != 24) @compileError("PfHcSiluKernarg must be 24 bytes");
    if (@sizeOf(DecHcCombNormKernarg) != 64) @compileError("DecHcCombNormKernarg must be 64 bytes");
    if (@sizeOf(PfMiscMtpPackKernarg) != 24) @compileError("PfMiscMtpPackKernarg must be 24 bytes");
}

pub const PF_GDN_SCAN_H_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_gdn_scan_h.s");
pub const PF_CONV_C_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_conv_c.s");
pub const PF_HC_CN_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_hc_cn.s");
pub const PF_HC_SILU_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_hc_silu.s");
pub const PF_MISC_PLE_GATE_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_misc_ple_gate.s");
pub const PF_MISC_PLE_CONV_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_misc_ple_conv.s");
pub const PF_MISC_ROWDOT_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_misc_rowdot.s");
pub const PF_MISC_ROWCOPY_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_misc_rowcopy.s");
pub const PF_CONV_C_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_conv_c.s");
pub const PF_MISC_PLE_GATE_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_misc_ple_gate.s");
pub const PF_MISC_PLE_CONV_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_misc_ple_conv.s");
pub const PF_MISC_ROWDOT_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_misc_rowdot.s");
pub const PF_MISC_ROWCOPY_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_misc_rowcopy.s");
pub const K_DEC_HC_COMB_NORM_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_dec_hc_comb_norm.s");
pub const PF_MISC_MTP_PACK_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_misc_mtp_pack.s");
pub const K_DELTA128_B4_FAST_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_delta128_b4_fast.s");
pub const K_HC_COMB_NORM_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_hc_comb_norm.s");
pub const K_HC_NORM_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_hc_norm.s");
pub const PF_MISC_MTP_PACK_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_misc_mtp_pack.s");

/// Exact launch limits for Wave 1B fused prefill recurrent / HC / conv kernels.
pub const GDN_SCAN_H_MAX_TOKENS: u32 = 2048;
pub const GDN_SCAN_H_QK_SCRATCH_BYTES: usize = 32 * 16384; // 524,288 B (16 KiB per V-head)
pub const GDN_SCAN_H_QKVZ_ROW_F16_ELEMS: usize = 12288; // Q[2048] | K[2048] | V[4096] | Z[4096]
pub const GDN_SCAN_H_OUT_Q8_ROW_BYTES: usize = 5120; // 4096 values -> 128 Q8_1 blocks * 40 B

pub const PfAuxDispatchError = error{
    ZeroTokens,
    TokensOverflow,
    InvalidMode,
    QkvzTooSmall,
    BaTooSmall,
    StateTooSmall,
    ConvStateTooSmall,
    ConvWeightTooSmall,
    ScratchTooSmall,
    OutTooSmall,
};

/// Fail-closed launch validator for `pf_gdn_scan_h` (`gfx1151`, `1 <= n_tok <= 2048`).
/// Requires `qkvz_rows >= ceil16(n_tok)` addressable rows and `524,288 B` global QK scratch.
pub fn validatePfGdnScanHDispatch(
    n_tok: u32,
    qkvz_f16_elems: usize,
    ba_elems: usize,
    state_elems: usize,
    conv_state_elems: usize,
    conv_w_elems: usize,
    qk_scratch_bytes: usize,
    out_q8_bytes: usize,
) PfAuxDispatchError!void {
    if (n_tok == 0) return PfAuxDispatchError.ZeroTokens;
    if (n_tok > GDN_SCAN_H_MAX_TOKENS) return PfAuxDispatchError.TokensOverflow;
    const padded_rows: usize = (@as(usize, n_tok) + 15) & ~@as(usize, 15);
    if (qkvz_f16_elems < padded_rows * GDN_SCAN_H_QKVZ_ROW_F16_ELEMS) return PfAuxDispatchError.QkvzTooSmall;
    if (ba_elems < @as(usize, n_tok) * BA_ROW_ELEMS) return PfAuxDispatchError.BaTooSmall;
    if (state_elems < STATE_ELEMS) return PfAuxDispatchError.StateTooSmall;
    if (conv_state_elems < 3 * QKV_ROW_ELEMS) return PfAuxDispatchError.ConvStateTooSmall;
    if (conv_w_elems < 4 * QKV_ROW_ELEMS) return PfAuxDispatchError.ConvWeightTooSmall;
    if (qk_scratch_bytes < GDN_SCAN_H_QK_SCRATCH_BYTES) return PfAuxDispatchError.ScratchTooSmall;
    if (out_q8_bytes < @as(usize, n_tok) * GDN_SCAN_H_OUT_Q8_ROW_BYTES) return PfAuxDispatchError.OutTooSmall;
}

/// Fail-closed launch validator for `pf_conv_c` (modes 0: f32 conv+SiLU, 1: f32 state carry, 2: f16 QKVZ state carry).
pub fn validatePfConvCDispatch(n_tok: u32, mode: u32, conv_state_elems: usize) PfAuxDispatchError!void {
    if (n_tok == 0) return PfAuxDispatchError.ZeroTokens;
    if (n_tok > GDN_SCAN_H_MAX_TOKENS) return PfAuxDispatchError.TokensOverflow;
    if (mode > 2) return PfAuxDispatchError.InvalidMode;
    if (conv_state_elems < 3 * QKV_ROW_ELEMS) return PfAuxDispatchError.ConvStateTooSmall;
}

/// Fail-closed launch validator for `pf_misc_ple_conv` (mode 0: dilated conv4+SiLU add, mode 1: 9-row state carry).
pub fn validatePfMiscPleConvDispatch(n_tok: u32, mode: u32, hist_elems: usize) PfAuxDispatchError!void {
    if (n_tok == 0) return PfAuxDispatchError.ZeroTokens;
    if (n_tok > GDN_SCAN_H_MAX_TOKENS) return PfAuxDispatchError.TokensOverflow;
    if (mode > 1) return PfAuxDispatchError.InvalidMode;
    if (hist_elems < 9 * QKV_ROW_ELEMS) return PfAuxDispatchError.ConvStateTooSmall;
}

/// Qwen4 Gated DeltaNet geometry for `pf_gdn_scan`:
/// 32 V-heads (grouped 2:1 onto 16 Q/K heads `hk = hv & 15`), head_dim = 128.
pub const V_HEADS: usize = 32;
pub const K_HEADS: usize = 16;
pub const HEAD_DIM: usize = 128;
pub const QKV_Q_ELEMS: usize = K_HEADS * HEAD_DIM; // 2048
pub const QKV_K_ELEMS: usize = K_HEADS * HEAD_DIM; // 2048
pub const QKV_V_ELEMS: usize = V_HEADS * HEAD_DIM; // 4096
pub const QKV_ROW_ELEMS: usize = QKV_Q_ELEMS + QKV_K_ELEMS + QKV_V_ELEMS; // 8192 (32768 B)
pub const BA_ROW_ELEMS: usize = 2 * V_HEADS; // 64: beta[32] | alpha[32] (256 B)
pub const STATE_HEAD_ELEMS: usize = HEAD_DIM * HEAD_DIM; // 16384 (65536 B)
pub const STATE_ELEMS: usize = V_HEADS * STATE_HEAD_ELEMS; // 524288
pub const GDN_TB: usize = 16;
pub const WORKGROUP_SIZE: u16 = 64;
pub const WORKGROUPS_X: u32 = 64;
pub const LDS_BYTES: u32 = 20736;

/// Exact IEEE-754 f32 literals embedded in `pf_gdn_scan.s` (`gen_pf.py`).
pub const EPS_BITS: u32 = 0x3586_37bd; // 1e-6f
pub const QSCALE_BITS: u32 = 0x3db5_04f3; // 1 / sqrt(128)
pub const LOG2E_BITS: u32 = 0x3fb8_aa3b; // log2(e)
pub const NLOG2E_BITS: u32 = 0xbfb8_aa3b; // -log2(e)
pub const LN2_BITS: u32 = 0x3f31_7218; // ln(2)
pub const SOFTPLUS_THRESH_BITS: u32 = 0x41a0_0000; // 20.0f

pub const EPS: f32 = @bitCast(EPS_BITS);
pub const QSCALE: f32 = @bitCast(QSCALE_BITS);
pub const LOG2E: f32 = @bitCast(LOG2E_BITS);
pub const NLOG2E: f32 = @bitCast(NLOG2E_BITS);
pub const LN2: f32 = @bitCast(LN2_BITS);
pub const SOFTPLUS_THRESH: f32 = @bitCast(SOFTPLUS_THRESH_BITS);

/// Maximum `n_tok` such that `s_lshl_b32 s30, s50, 15` (`t * 32768`) does not wrap u32.
pub const MAX_TOKENS: u32 = (1 << 17) - 16; // 131056 (keeps ceil16(n_tok)*32768 <= 2^32 - 32768)

/// 72-byte kernarg ABI for `pf_gdn_scan` (shared with `k_gdn_norm_gate_q8`).
pub const PfGdnScanKernarg = extern struct {
    out_q8_ptr: u64,
    qkv_conv_ptr: u64,
    z_ptr: u64,
    ba_ptr: u64,
    state_ptr: u64,
    dt_bias_ptr: u64,
    ssm_a_ptr: u64,
    ssm_norm_ptr: u64,
    n_tok: u32,
    pad: u32 = 0,
};

/// 128-byte kernarg ABI for `k_delta128_b8_fast` (8-token speculative GDN with per-token checkpoints).
pub const Delta128B8FastKernarg = extern struct {
    gdn_out_q8_base: u64,
    qkv_conv_base: u64,
    z_base: u64,
    ba_base: u64,
    s_in: u64,
    dt_bias: u64,
    ssm_a: u64,
    ssm_norm: u64,
    s_out: [8]u64,
};

/// 128-byte kernarg ABI for `k_delta128_b8_sparse` (8-token sparse checkpoints at t=3,7 + 1..3 replay).
pub const Delta128B8SparseKernarg = extern struct {
    gdn_out_q8_base: u64,
    qkv_out_base: u64,
    z_base: u64,
    ba_base: u64,
    s_in: u64,
    dt_bias: u64,
    ssm_a: u64,
    ssm_norm: u64,
    qkv_in_base: u64,
    n_tok: u32,
    replay_mode: u32,
    reserved0: u64 = 0,
    s_out_3: u64,
    reserved1: [3]u64 = @splat(0),
    s_out_last: u64,
};

/// 128-byte kernarg ABI for `k_delta128_cb` (continuous batching B=1..4 independent slots).
pub const Delta128CbKernarg = extern struct {
    gdn_out_q8_base: u64,
    qkv_conv_base: u64,
    z_base: u64,
    ba_base: u64,
    unused: u64 = 0,
    dt_bias: u64,
    ssm_a: u64,
    ssm_norm: u64,
    s_slot: [4]u64,
    reserved: [4]u64 = @splat(0),
};

comptime {
    if (@sizeOf(PfGdnScanKernarg) != 72) @compileError("PfGdnScanKernarg must be 72 bytes");
    if (@offsetOf(PfGdnScanKernarg, "out_q8_ptr") != 0x00) @compileError("out_q8_ptr offset mismatch");
    if (@offsetOf(PfGdnScanKernarg, "qkv_conv_ptr") != 0x08) @compileError("qkv_conv_ptr offset mismatch");
    if (@offsetOf(PfGdnScanKernarg, "z_ptr") != 0x10) @compileError("z_ptr offset mismatch");
    if (@offsetOf(PfGdnScanKernarg, "ba_ptr") != 0x18) @compileError("ba_ptr offset mismatch");
    if (@offsetOf(PfGdnScanKernarg, "state_ptr") != 0x20) @compileError("state_ptr offset mismatch");
    if (@offsetOf(PfGdnScanKernarg, "dt_bias_ptr") != 0x28) @compileError("dt_bias_ptr offset mismatch");
    if (@offsetOf(PfGdnScanKernarg, "ssm_a_ptr") != 0x30) @compileError("ssm_a_ptr offset mismatch");
    if (@offsetOf(PfGdnScanKernarg, "ssm_norm_ptr") != 0x38) @compileError("ssm_norm_ptr offset mismatch");
    if (@offsetOf(PfGdnScanKernarg, "n_tok") != 0x40) @compileError("n_tok offset mismatch");

    if (@sizeOf(Delta128B8FastKernarg) != 128) @compileError("Delta128B8FastKernarg must be 128 bytes");
    if (@offsetOf(Delta128B8FastKernarg, "s_out") != 0x40) @compileError("s_out offset mismatch");

    if (@sizeOf(Delta128B8SparseKernarg) != 128) @compileError("Delta128B8SparseKernarg must be 128 bytes");
    if (@offsetOf(Delta128B8SparseKernarg, "qkv_in_base") != 0x40) @compileError("qkv_in_base offset mismatch");
    if (@offsetOf(Delta128B8SparseKernarg, "s_out_3") != 0x58) @compileError("s_out_3 offset mismatch");
    if (@offsetOf(Delta128B8SparseKernarg, "s_out_last") != 0x78) @compileError("s_out_last offset mismatch");

    if (@sizeOf(Delta128CbKernarg) != 128) @compileError("Delta128CbKernarg must be 128 bytes");
    if (@offsetOf(Delta128CbKernarg, "s_slot") != 0x40) @compileError("s_slot offset mismatch");
}

pub const PF_GDN_SCAN_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_gdn_scan.s");
pub const PF_GDN_SCAN_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_gdn_scan.s");
pub const PF_GDN_SCAN_HF_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_gdn_scan_hf.s");
pub const PF_GDN_SCAN_HF_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_gdn_scan_hf.s");
pub const DELTA128_B8_FAST_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_delta128_b8_fast.s");
pub const DELTA128_B8_FAST_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_delta128_b8_fast.s");
pub const DELTA128_B8_FAST_HF_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_delta128_b8_fast_hf.s");
pub const DELTA128_B8_FAST_HF_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_delta128_b8_fast_hf.s");
pub const DELTA128_B8_SPARSE_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_delta128_b8_sparse.s");
pub const DELTA128_B8_SPARSE_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_delta128_b8_sparse.s");
pub const DELTA128_CB_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_delta128_cb.s");
pub const DELTA128_CB_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_delta128_cb.s");
pub const DELTA128_CB_HF_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_delta128_cb_hf.s");
pub const DELTA128_CB_HF_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_delta128_cb_hf.s");
pub const DELTA128_B4_FAST_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_delta128_b4_fast.s");
pub const DELTA128_B4_FAST_HF_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_delta128_b4_fast_hf.s");
pub const DELTA128_B4_FAST_HF_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/k_delta128_b4_fast_hf.s");

comptime {
    @setEvalBranchQuota(500_000);
    for ([_]hsaco.AsmKernelContract{
        DELTA128_B4_FAST_GFX1151_CONTRACT,
        DELTA128_B4_FAST_HF_GFX1151_CONTRACT,
        DELTA128_B4_FAST_HF_GFX1201_CONTRACT,
    }) |c| {
        if (c.kernarg_bytes != 96) @compileError("delta128_b4_fast kernarg mismatch");
        if (c.lds_bytes != 0) @compileError("delta128_b4_fast lds must be 0");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("delta128_b4_fast fp_mode mismatch");
    }
    for ([_]hsaco.AsmKernelContract{
        PF_GDN_SCAN_GFX1151_CONTRACT,
        PF_GDN_SCAN_GFX1201_CONTRACT,
        PF_GDN_SCAN_HF_GFX1151_CONTRACT,
        PF_GDN_SCAN_HF_GFX1201_CONTRACT,
    }) |c| {
        if (c.kernarg_bytes != @sizeOf(PfGdnScanKernarg)) @compileError("pf_gdn_scan kernarg mismatch");
        if (c.lds_bytes != LDS_BYTES) @compileError("pf_gdn_scan lds mismatch");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("pf_gdn_scan fp_mode mismatch");
    }
    for ([_]hsaco.AsmKernelContract{
        DELTA128_B8_FAST_GFX1151_CONTRACT,
        DELTA128_B8_FAST_GFX1201_CONTRACT,
        DELTA128_B8_FAST_HF_GFX1151_CONTRACT,
        DELTA128_B8_FAST_HF_GFX1201_CONTRACT,
        DELTA128_B8_SPARSE_GFX1151_CONTRACT,
        DELTA128_B8_SPARSE_GFX1201_CONTRACT,
        DELTA128_CB_GFX1151_CONTRACT,
        DELTA128_CB_GFX1201_CONTRACT,
        DELTA128_CB_HF_GFX1151_CONTRACT,
        DELTA128_CB_HF_GFX1201_CONTRACT,
    }) |c| {
        if (c.kernarg_bytes != 128) @compileError("delta128 decode kernarg mismatch");
        if (c.lds_bytes != 0) @compileError("delta128 decode lds must be 0");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("delta128 decode fp_mode mismatch");
    }
}

pub const GdnScanDispatchError = error{
    TokensOverflow,
    QkvTooSmall,
    BaTooSmall,
    StateTooSmall,
    DtBiasTooSmall,
    SsmATooSmall,
};

/// Minimum addressable rows in `qkv_conv`: the hardware loads 16 V-rows per block (`ceil16(n_tok)`)
/// unconditionally before ignoring rows `>= n_tok`.
pub fn requiredQkvRows(n_tok: u32) usize {
    return std.mem.alignForward(usize, @intCast(n_tok), GDN_TB);
}

pub fn validateGdnScanDispatch(
    n_tok: u32,
    qkv_len: usize,
    ba_len: usize,
    state_len: usize,
    dt_bias_len: usize,
    ssm_a_len: usize,
) GdnScanDispatchError!void {
    if (n_tok > MAX_TOKENS) return GdnScanDispatchError.TokensOverflow;
    const req_qkv = std.math.mul(usize, requiredQkvRows(n_tok), QKV_ROW_ELEMS) catch return GdnScanDispatchError.TokensOverflow;
    const req_ba = std.math.mul(usize, @intCast(n_tok), BA_ROW_ELEMS) catch return GdnScanDispatchError.TokensOverflow;
    if (qkv_len < req_qkv) return GdnScanDispatchError.QkvTooSmall;
    if (ba_len < req_ba) return GdnScanDispatchError.BaTooSmall;
    if (state_len < STATE_ELEMS) return GdnScanDispatchError.StateTooSmall;
    if (dt_bias_len < V_HEADS) return GdnScanDispatchError.DtBiasTooSmall;
    if (ssm_a_len < V_HEADS) return GdnScanDispatchError.SsmATooSmall;
}

/// Exact hardware wave32 sum matching `gen_pf.py:wave_sum`:
///   DPP `quad_perm:[1,0,3,2]` -> `quad_perm:[2,3,0,1]` -> `row_ror:4` -> `row_ror:8` -> `permlanex16` + `v_add_f32`.
/// Returns all 32 per-lane sums: `row_ror:4`/`row_ror:8` are not symmetric across quads, so
/// quads 0/2 evaluate `(Q0+Q3)+(Q1+Q2)` while quads 1/3 evaluate `(Q0+Q1)+(Q2+Q3)`, which can
/// differ by 1 ULP and is used per-lane to scale that lane's 4 Q and 4 K dims.
fn hwWaveSumRowRor(vals: *const [32]f32) [32]f32 {
    var a: [32]f32 = vals.*;
    var b: [32]f32 = undefined;

    // 1. quad_perm:[1,0,3,2] (lane ^ 1)
    for (0..32) |l| b[l] = a[l] + a[l ^ 1];
    // 2. quad_perm:[2,3,0,1] (lane ^ 2)
    for (0..32) |l| a[l] = b[l] + b[l ^ 2];
    // 3. row_ror:4 (rotate right by 4 within each 16-lane row)
    for (0..32) |l| {
        const row = l & 16;
        const src = row | ((l -% 4) & 15);
        b[l] = a[l] + a[src];
    }
    // 4. row_ror:8 (rotate right by 8 within each 16-lane row)
    for (0..32) |l| {
        const row = l & 16;
        const src = row | ((l -% 8) & 15);
        a[l] = b[l] + b[src];
    }
    // 5. permlanex16 (other 16-lane half) + v_add_f32 (each lane keeps its own reduction order)
    var out: [32]f32 = undefined;
    for (0..32) |l| out[l] = a[l] + a[l ^ 16];
    return out;
}

/// V-head to Q/K-head mapping:
///   - `gguf_mod16`: GGUF / llama.cpp interleaved layout (`hk = hv & 15`)
///   - `hf_div2`:    HuggingFace SafeTensors HINT2-8 grouped layout (`hk = hv >> 1`)
pub const GdnHeadOrder = enum {
    gguf_mod16,
    hf_div2,

    pub inline fn kHead(self: GdnHeadOrder, hv: usize) usize {
        return switch (self) {
            .gguf_mod16 => hv & (K_HEADS - 1),
            .hf_div2 => hv >> 1,
        };
    }
};

/// Single-owner exact CPU reference for `pf_gdn_scan` (`gguf_mod16`) and `pf_gdn_scan_hf` (`hf_div2`).
pub fn pfGdnScanRef(
    qkv_conv: []f32,
    ba: []const f32,
    state: []f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    n_tok: u32,
    oracle: UnaryOracle,
) GdnScanDispatchError!void {
    return pfGdnScanRefWithHeadOrder(qkv_conv, ba, state, dt_bias, ssm_a, n_tok, oracle, .gguf_mod16);
}

pub fn pfGdnScanRefWithHeadOrder(
    qkv_conv: []f32,
    ba: []const f32,
    state: []f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    n_tok: u32,
    oracle: UnaryOracle,
    head_order: GdnHeadOrder,
) GdnScanDispatchError!void {
    try validateGdnScanDispatch(n_tok, qkv_conv.len, ba.len, state.len, dt_bias.len, ssm_a.len);
    if (n_tok == 0) return;

    const n: usize = @intCast(n_tok);
    var qn: [HEAD_DIM]f32 = undefined;
    var kn: [HEAD_DIM]f32 = undefined;
    var v_in: [HEAD_DIM]f32 = undefined;
    var lane_q2: [32]f32 = undefined;
    var lane_k2: [32]f32 = undefined;

    for (0..V_HEADS) |hv| {
        const hk = head_order.kHead(hv);
        const dt_b = dt_bias[hv];
        const a_h = ssm_a[hv];
        const s_head = state[hv * STATE_HEAD_ELEMS ..][0..STATE_HEAD_ELEMS];

        for (0..n) |t| {
            const row = qkv_conv[t * QKV_ROW_ELEMS ..][0..QKV_ROW_ELEMS];
            const q_row = row[hk * HEAD_DIM ..][0..HEAD_DIM];
            const k_row = row[QKV_Q_ELEMS + hk * HEAD_DIM ..][0..HEAD_DIM];
            const v_row = row[QKV_Q_ELEMS + QKV_K_ELEMS + hv * HEAD_DIM ..][0..HEAD_DIM];

            // Phase A: exact wave32 L2-norm of Q and K (per-lane 4-wide FMA + hwWaveSumRowRor).
            for (0..32) |lane| {
                const d0 = lane * 4;
                var sq = q_row[d0] * q_row[d0];
                sq = @mulAdd(f32, q_row[d0 + 1], q_row[d0 + 1], sq);
                sq = @mulAdd(f32, q_row[d0 + 2], q_row[d0 + 2], sq);
                sq = @mulAdd(f32, q_row[d0 + 3], q_row[d0 + 3], sq);
                lane_q2[lane] = sq;

                var sk = k_row[d0] * k_row[d0];
                sk = @mulAdd(f32, k_row[d0 + 1], k_row[d0 + 1], sk);
                sk = @mulAdd(f32, k_row[d0 + 2], k_row[d0 + 2], sk);
                sk = @mulAdd(f32, k_row[d0 + 3], k_row[d0 + 3], sk);
                lane_k2[lane] = sk;
            }
            const sum_q = hwWaveSumRowRor(&lane_q2);
            const sum_k = hwWaveSumRowRor(&lane_k2);
            for (0..32) |lane| {
                const inv_q = QSCALE * oracle.evalF32(.rsq, EPS + sum_q[lane]);
                const inv_k = oracle.evalF32(.rsq, EPS + sum_k[lane]);
                const d0 = lane * 4;
                inline for (0..4) |off| {
                    qn[d0 + off] = q_row[d0 + off] * inv_q;
                    kn[d0 + off] = k_row[d0 + off] * inv_k;
                }
            }
            for (0..HEAD_DIM) |i| {
                v_in[i] = v_row[i];
            }

            // Gate scalars b = sigmoid(beta), g = exp(ssm_a * softplus(dt_bias + alpha)).
            const ba_row = ba[t * BA_ROW_ELEMS ..][0..BA_ROW_ELEMS];
            const beta = ba_row[hv];
            const alpha = ba_row[V_HEADS + hv];

            const b_val = oracle.evalF32(.rcp, 1.0 + oracle.evalF32(.exp, NLOG2E * beta));
            const x = dt_b + alpha;
            const sp_raw = LN2 * oracle.evalF32(.log, 1.0 + oracle.evalF32(.exp, LOG2E * x));
            const sp = if (SOFTPLUS_THRESH < x) x else sp_raw;
            const g_val = oracle.evalF32(.exp, LOG2E * (a_h * sp));

            // Phase B: column-independent recurrence (exact 4-way split accumulators matching v32..35 / v36..39).
            for (0..HEAD_DIM) |j| {
                var kv_acc = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
                for (0..HEAD_DIM) |i| {
                    kv_acc[i & 3] = @mulAdd(f32, kn[i], s_head[i * HEAD_DIM + j], kv_acc[i & 3]);
                }
                const kv = (kv_acc[0] + kv_acc[1]) + (kv_acc[2] + kv_acc[3]);
                const delta = (v_in[j] - kv * g_val) * b_val;

                var o_acc = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
                for (0..HEAD_DIM) |i| {
                    const s_new = @mulAdd(f32, kn[i], delta, s_head[i * HEAD_DIM + j] * g_val);
                    s_head[i * HEAD_DIM + j] = s_new;
                    o_acc[i & 3] = @mulAdd(f32, qn[i], s_new, o_acc[i & 3]);
                }
                v_row[j] = (o_acc[0] + o_acc[1]) + (o_acc[2] + o_acc[3]);
            }
        }
    }
}

/// Exact hardware wave32 sum matching `k_delta128_{b8_fast,b8_sparse,cb}.s`:
///   DPP `quad_perm:[1,0,3,2]` (`^1`) -> `quad_perm:[2,3,0,1]` (`^2`) ->
///   `row_xmask:4` (`^4`) -> `row_xmask:8` (`^8`) ->
///   `ds_bpermute` lane 16 (`v10 = 64`) + `v_add_f32` -> `v_readfirstlane_b32` (lane 0 broadcast).
/// Every lane receives lane 0's symmetric binary-tree sum:
///   `((Q0 + Q1) + (Q2 + Q3)) + ((Q4 + Q5) + (Q6 + Q7))`.
fn hwWaveSumXorLane0(vals: *const [32]f32) f32 {
    var a: [32]f32 = vals.*;
    var b: [32]f32 = undefined;
    for (0..32) |l| b[l] = a[l] + a[l ^ 1];
    for (0..32) |l| a[l] = b[l] + b[l ^ 2];
    for (0..32) |l| b[l] = a[l] + a[l ^ 4];
    for (0..32) |l| a[l] = b[l] + b[l ^ 8];
    return a[0] + a[16];
}

/// Exact single-token hardware-order GDN decode step matching all three `k_delta128_*`
/// assembly kernels (`k_delta128_b8_fast.s`, `k_delta128_b8_sparse.s`, `k_delta128_cb.s`):
///   1. Pre-multiplies `state[hv]` by `g_val` (`v_mul_f32 v32..95, v5, v32..95`) BEFORE `kv`.
///   2. Computes Q/K L2-norm via `hwWaveSumXorLane0` (`row_xmask:4/8` + `ds_bpermute` lane 16 +
///      `v_readfirstlane_b32`), so all 32 lanes use lane 0's symmetric sum.
///   3. Accumulates `kv` per quad (`quad = 0..7`, rows `quad*16 .. quad*16+15` in ascending FMA
///      order) and reduces across quads with 3-step XOR (`row_xmask:4`, `row_xmask:8`, `^16`).
///   4. Computes `delta = b_val * (v[j] - kv)`.
///   5. Updates `s[i,j] = fma(kn[i], delta, s[i,j])` and accumulates `o[j]` in the same
///      8-quad x 16-row ascending FMA + 3-step XOR reduction order.
///
/// NOTE: This hardware order intentionally differs at the ULP level from `pf_gdn_scan`
/// (`hwWaveSumRowRor` asymmetric per-lane norm + deferred `g` multiply + 4-way mod-4 split accumulators).
fn gdnDecodeStepOneToken(
    qkv_in_row: []const f32,
    v_out_row: ?[]f32,
    ba_row: []const f32,
    state: []f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    oracle: UnaryOracle,
    head_order: GdnHeadOrder,
) void {
    var qn: [HEAD_DIM]f32 = undefined;
    var kn: [HEAD_DIM]f32 = undefined;
    var v_in: [HEAD_DIM]f32 = undefined;
    var lane_q2: [32]f32 = undefined;
    var lane_k2: [32]f32 = undefined;

    for (0..V_HEADS) |hv| {
        const hk = head_order.kHead(hv);
        const q_row = qkv_in_row[hk * HEAD_DIM ..][0..HEAD_DIM];
        const k_row = qkv_in_row[QKV_Q_ELEMS + hk * HEAD_DIM ..][0..HEAD_DIM];
        const v_src = qkv_in_row[QKV_Q_ELEMS + QKV_K_ELEMS + hv * HEAD_DIM ..][0..HEAD_DIM];
        const s_head = state[hv * STATE_HEAD_ELEMS ..][0..STATE_HEAD_ELEMS];

        const beta = ba_row[hv];
        const alpha = ba_row[V_HEADS + hv];
        const b_val = oracle.evalF32(.rcp, 1.0 + oracle.evalF32(.exp, NLOG2E * beta));
        const x = dt_bias[hv] + alpha;
        const sp_raw = LN2 * oracle.evalF32(.log, 1.0 + oracle.evalF32(.exp, LOG2E * x));
        const sp = if (SOFTPLUS_THRESH < x) x else sp_raw;
        const g_val = oracle.evalF32(.exp, LOG2E * (ssm_a[hv] * sp));

        // 1. Pre-multiply all 128x128 state registers by g_val before kv dot product.
        for (0..STATE_HEAD_ELEMS) |idx| {
            s_head[idx] = g_val * s_head[idx];
        }

        // 2. Q and K L2-norm using lane-0-broadcast XOR butterfly.
        for (0..32) |lane| {
            const d0 = lane * 4;
            var sq = q_row[d0] * q_row[d0];
            sq = @mulAdd(f32, q_row[d0 + 1], q_row[d0 + 1], sq);
            sq = @mulAdd(f32, q_row[d0 + 2], q_row[d0 + 2], sq);
            sq = @mulAdd(f32, q_row[d0 + 3], q_row[d0 + 3], sq);
            lane_q2[lane] = sq;

            var sk = k_row[d0] * k_row[d0];
            sk = @mulAdd(f32, k_row[d0 + 1], k_row[d0 + 1], sk);
            sk = @mulAdd(f32, k_row[d0 + 2], k_row[d0 + 2], sk);
            sk = @mulAdd(f32, k_row[d0 + 3], k_row[d0 + 3], sk);
            lane_k2[lane] = sk;
        }
        const total_q = hwWaveSumXorLane0(&lane_q2);
        const total_k = hwWaveSumXorLane0(&lane_k2);
        const inv_q = QSCALE * oracle.evalF32(.rsq, EPS + total_q);
        const inv_k = oracle.evalF32(.rsq, EPS + total_k);
        for (0..HEAD_DIM) |i| {
            qn[i] = inv_q * q_row[i];
            kn[i] = inv_k * k_row[i];
            v_in[i] = v_src[i];
        }

        // 3-5. Per-column 8-quad x 16-row ascending FMA + 3-step XOR quad reduction.
        for (0..HEAD_DIM) |j| {
            var kv_q: [8]f32 = undefined;
            for (0..8) |quad| {
                var acc: f32 = 0.0;
                for (0..16) |r| {
                    const i = quad * 16 + r;
                    acc = @mulAdd(f32, kn[i], s_head[i * HEAD_DIM + j], acc);
                }
                kv_q[quad] = acc;
            }
            const kv = ((kv_q[0] + kv_q[1]) + (kv_q[2] + kv_q[3])) +
                ((kv_q[4] + kv_q[5]) + (kv_q[6] + kv_q[7]));
            const delta = b_val * (v_in[j] - kv);

            var o_q: [8]f32 = undefined;
            for (0..8) |quad| {
                var acc: f32 = 0.0;
                for (0..16) |r| {
                    const i = quad * 16 + r;
                    const s_new = @mulAdd(f32, kn[i], delta, s_head[i * HEAD_DIM + j]);
                    s_head[i * HEAD_DIM + j] = s_new;
                    acc = @mulAdd(f32, qn[i], s_new, acc);
                }
                o_q[quad] = acc;
            }
            if (v_out_row) |vo| {
                vo[hv * HEAD_DIM + j] = ((o_q[0] + o_q[1]) + (o_q[2] + o_q[3])) +
                    ((o_q[4] + o_q[5]) + (o_q[6] + o_q[7]));
            }
        }
    }
}

/// CPU reference for `k_delta128_b8_fast`: runs 8 tokens, writes pre-norm outputs in-place into
/// `qkv_conv[t].V`, and writes every per-token rollback state checkpoint `s_out[0..7]`.
pub fn delta128B8FastRef(
    allocator: std.mem.Allocator,
    qkv_conv: []f32,
    ba: []const f32,
    s_in: []const f32,
    s_out: [8][]f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    oracle: UnaryOracle,
) (GdnScanDispatchError || error{OutOfMemory})!void {
    if (qkv_conv.len < 8 * QKV_ROW_ELEMS) return GdnScanDispatchError.QkvTooSmall;
    if (ba.len < 8 * BA_ROW_ELEMS) return GdnScanDispatchError.BaTooSmall;
    if (s_in.len < STATE_ELEMS) return GdnScanDispatchError.StateTooSmall;
    for (s_out) |so| if (so.len < STATE_ELEMS) return GdnScanDispatchError.StateTooSmall;
    if (dt_bias.len < V_HEADS) return GdnScanDispatchError.DtBiasTooSmall;
    if (ssm_a.len < V_HEADS) return GdnScanDispatchError.SsmATooSmall;

    const cur = try allocator.dupe(f32, s_in[0..STATE_ELEMS]);
    defer allocator.free(cur);
    for (0..8) |t| {
        const row = qkv_conv[t * QKV_ROW_ELEMS ..][0..QKV_ROW_ELEMS];
        const v_out = row[QKV_Q_ELEMS + QKV_K_ELEMS ..][0..QKV_V_ELEMS];
        gdnDecodeStepOneToken(row, v_out, ba[t * BA_ROW_ELEMS ..][0..BA_ROW_ELEMS], cur, dt_bias, ssm_a, oracle, .gguf_mod16);
        @memcpy(s_out[t][0..STATE_ELEMS], cur);
    }
}

/// CPU reference for `k_delta128_b8_sparse`:
/// - `replay_mode == false`: runs 8 tokens reading read-only `qkv_in`, writing pre-norm out to
///   `qkv_out[t].V`, saving ONLY `s_out_3` (after t=3) and `s_out_last` (after t=7).
/// - `replay_mode == true`: replays `n_tok` (1..3) tokens from `s_in` without writing `qkv_out`,
///   storing final state into `s_out_last`.
pub fn delta128B8SparseRef(
    allocator: std.mem.Allocator,
    qkv_in: []const f32,
    qkv_out: ?[]f32,
    ba: []const f32,
    s_in: []const f32,
    s_out_3: ?[]f32,
    s_out_last: []f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    n_tok: usize,
    replay_mode: bool,
    oracle: UnaryOracle,
) (GdnScanDispatchError || error{OutOfMemory})!void {
    if (n_tok == 0 or n_tok > 8) return GdnScanDispatchError.TokensOverflow;
    if (qkv_in.len < n_tok * QKV_ROW_ELEMS) return GdnScanDispatchError.QkvTooSmall;
    if (ba.len < n_tok * BA_ROW_ELEMS) return GdnScanDispatchError.BaTooSmall;
    if (s_in.len < STATE_ELEMS or s_out_last.len < STATE_ELEMS) return GdnScanDispatchError.StateTooSmall;
    if (!replay_mode) {
        if (qkv_out == null or qkv_out.?.len < n_tok * QKV_ROW_ELEMS) return GdnScanDispatchError.QkvTooSmall;
        if (n_tok >= 4 and (s_out_3 == null or s_out_3.?.len < STATE_ELEMS)) return GdnScanDispatchError.StateTooSmall;
    }
    if (dt_bias.len < V_HEADS) return GdnScanDispatchError.DtBiasTooSmall;
    if (ssm_a.len < V_HEADS) return GdnScanDispatchError.SsmATooSmall;

    const cur = try allocator.dupe(f32, s_in[0..STATE_ELEMS]);
    defer allocator.free(cur);
    for (0..n_tok) |t| {
        const in_row = qkv_in[t * QKV_ROW_ELEMS ..][0..QKV_ROW_ELEMS];
        const v_out: ?[]f32 = if (!replay_mode)
            qkv_out.?[t * QKV_ROW_ELEMS + QKV_Q_ELEMS + QKV_K_ELEMS ..][0..QKV_V_ELEMS]
        else
            null;
        gdnDecodeStepOneToken(in_row, v_out, ba[t * BA_ROW_ELEMS ..][0..BA_ROW_ELEMS], cur, dt_bias, ssm_a, oracle, .gguf_mod16);
        if (!replay_mode and t == 3) {
            @memcpy(s_out_3.?[0..STATE_ELEMS], cur);
        }
    }
    @memcpy(s_out_last[0..STATE_ELEMS], cur);
}

/// CPU reference for `k_delta128_cb`: steps `batch` (1..4) independent continuous-batching slots
/// in-place, matching solo 1-token GDN step per slot with zero cross-slot bleed.
pub fn delta128CbRef(
    qkv_conv: []f32,
    ba: []const f32,
    slot_states: []const []f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    oracle: UnaryOracle,
) GdnScanDispatchError!void {
    return delta128CbRefWithHeadOrder(qkv_conv, ba, slot_states, dt_bias, ssm_a, oracle, .gguf_mod16);
}

pub fn delta128CbRefWithHeadOrder(
    qkv_conv: []f32,
    ba: []const f32,
    slot_states: []const []f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    oracle: UnaryOracle,
    head_order: GdnHeadOrder,
) GdnScanDispatchError!void {
    const batch = slot_states.len;
    if (batch == 0 or batch > 4) return GdnScanDispatchError.TokensOverflow;
    if (qkv_conv.len < batch * QKV_ROW_ELEMS) return GdnScanDispatchError.QkvTooSmall;
    if (ba.len < batch * BA_ROW_ELEMS) return GdnScanDispatchError.BaTooSmall;
    if (dt_bias.len < V_HEADS) return GdnScanDispatchError.DtBiasTooSmall;
    if (ssm_a.len < V_HEADS) return GdnScanDispatchError.SsmATooSmall;
    for (slot_states) |st| if (st.len < STATE_ELEMS) return GdnScanDispatchError.StateTooSmall;

    for (0..batch) |b| {
        const row = qkv_conv[b * QKV_ROW_ELEMS ..][0..QKV_ROW_ELEMS];
        const v_out = row[QKV_Q_ELEMS + QKV_K_ELEMS ..][0..QKV_V_ELEMS];
        gdnDecodeStepOneToken(row, v_out, ba[b * BA_ROW_ELEMS ..][0..BA_ROW_ELEMS], slot_states[b], dt_bias, ssm_a, oracle, head_order);
    }
}

// ── Tests: Manifest, Provenance, Dispatch Validation, and f64 Oracle Cross-Check ──

test "quickgroup-rdna-recurrent: manifests, dual-chip contracts (gfx1151 + gfx1201), and provenance + mutants" {
    const a = std.testing.allocator;

    for ([_]struct { chip: []const u8, c: hsaco.AsmKernelContract }{
        .{ .chip = "gfx1151", .c = PF_GDN_SCAN_GFX1151_CONTRACT },
        .{ .chip = "gfx1201", .c = PF_GDN_SCAN_GFX1201_CONTRACT },
    }) |tc| {
        try std.testing.expectEqualStrings(tc.chip, tc.c.chip);
        try std.testing.expectEqualStrings("pf_gdn_scan", tc.c.entry);
        try std.testing.expectEqual(@as(u32, LDS_BYTES), tc.c.lds_bytes);
        try std.testing.expectEqual(@as(u32, 72), tc.c.kernarg_bytes);
        try std.testing.expectEqual(@as(u32, 256), tc.c.vgpr_count);
        try std.testing.expectEqual(@as(u32, 32), tc.c.wave_size);
    }

    for ([_][]const u8{
        "kernels/gfx1151/pf_gdn_scan.s",
        "kernels/gfx1201/pf_gdn_scan.s",
        "kernels/gfx1151/k_delta128_b8_fast.s",
        "kernels/gfx1201/k_delta128_b8_fast.s",
        "kernels/gfx1151/k_delta128_b8_sparse.s",
        "kernels/gfx1201/k_delta128_b8_sparse.s",
        "kernels/gfx1151/k_delta128_cb.s",
        "kernels/gfx1201/k_delta128_cb.s",
        "kernels/gfx1151/pf_gdn_scan_h.s",
        "kernels/gfx1151/pf_conv_c.s",
        "kernels/gfx1151/pf_hc_cn.s",
        "kernels/gfx1151/pf_hc_silu.s",
        "kernels/gfx1151/pf_misc_ple_gate.s",
        "kernels/gfx1151/pf_misc_ple_conv.s",
        "kernels/gfx1151/pf_misc_rowdot.s",
        "kernels/gfx1151/pf_misc_rowcopy.s",
        "kernels/gfx1201/pf_conv_c.s",
        "kernels/gfx1201/pf_misc_ple_gate.s",
        "kernels/gfx1201/pf_misc_ple_conv.s",
        "kernels/gfx1201/pf_misc_rowdot.s",
        "kernels/gfx1201/pf_misc_rowcopy.s",
        "kernels/gfx1151/k_dec_hc_comb_norm.s",
        "kernels/gfx1151/pf_misc_mtp_pack.s",
        "kernels/gfx1151/k_delta128_b4_fast.s",
        "kernels/gfx1151/k_dec_hc_norm.s",
        "kernels/gfx1201/k_delta128_b4_fast.s",
        "kernels/gfx1201/k_hc_comb_norm.s",
        "kernels/gfx1201/k_hc_norm.s",
        "kernels/gfx1201/pf_misc_mtp_pack.s",
        "kernels/gfx1151/pf_gdn_scan_hf.s",
        "kernels/gfx1201/pf_gdn_scan_hf.s",
        "kernels/gfx1151/k_delta128_cb_hf.s",
        "kernels/gfx1201/k_delta128_cb_hf.s",
        "kernels/gfx1151/k_delta128_b4_fast_hf.s",
        "kernels/gfx1201/k_delta128_b4_fast_hf.s",
        "kernels/gfx1151/k_delta128_b8_fast_hf.s",
        "kernels/gfx1201/k_delta128_b8_fast_hf.s",
    }) |rel| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, rel),
        );
    }

    try std.testing.expectEqualStrings("pf_gdn_scan_h", PF_GDN_SCAN_H_GFX1151_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 41472), PF_GDN_SCAN_H_GFX1151_CONTRACT.lds_bytes);
    try std.testing.expectEqual(@as(u32, 96), PF_GDN_SCAN_H_GFX1151_CONTRACT.kernarg_bytes);
    try std.testing.expectEqualStrings("pf_hc_cn", PF_HC_CN_GFX1151_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 1024), PF_HC_CN_GFX1151_CONTRACT.lds_bytes);
    try std.testing.expectEqualStrings("pf_conv_c", PF_CONV_C_GFX1201_CONTRACT.entry);
    try std.testing.expectEqualStrings("k_dec_hc_comb_norm", K_DEC_HC_COMB_NORM_GFX1151_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 1024), K_DEC_HC_COMB_NORM_GFX1151_CONTRACT.lds_bytes);
    try std.testing.expectEqual(@as(u32, 64), K_DEC_HC_COMB_NORM_GFX1151_CONTRACT.kernarg_bytes);
    try std.testing.expectEqualStrings("pf_misc_mtp_pack", PF_MISC_MTP_PACK_GFX1151_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 24), PF_MISC_MTP_PACK_GFX1151_CONTRACT.kernarg_bytes);
    try std.testing.expectEqualStrings("k_delta128_b4_fast", K_DELTA128_B4_FAST_GFX1201_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 96), K_DELTA128_B4_FAST_GFX1201_CONTRACT.kernarg_bytes);
    try std.testing.expectEqualStrings("k_hc_comb_norm", K_HC_COMB_NORM_GFX1201_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 1024), K_HC_COMB_NORM_GFX1201_CONTRACT.lds_bytes);
    try std.testing.expectEqualStrings("k_hc_norm", K_HC_NORM_GFX1201_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 1024), K_HC_NORM_GFX1201_CONTRACT.lds_bytes);
    try std.testing.expectEqualStrings("pf_misc_mtp_pack", PF_MISC_MTP_PACK_GFX1201_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 24), PF_MISC_MTP_PACK_GFX1201_CONTRACT.kernarg_bytes);

    const blobs = [_]hsaco.ProvenanceBlob{
        .{ .local_path = "kernels/gfx1151/pf_gdn_scan.s", .bytes = PF_GDN_SCAN_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/pf_gdn_scan.s", .bytes = PF_GDN_SCAN_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/k_delta128_b8_fast.s", .bytes = K_DELTA128_B8_FAST_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/k_delta128_b8_fast.s", .bytes = K_DELTA128_B8_FAST_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/k_delta128_b8_sparse.s", .bytes = K_DELTA128_B8_SPARSE_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/k_delta128_b8_sparse.s", .bytes = K_DELTA128_B8_SPARSE_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/k_delta128_cb.s", .bytes = K_DELTA128_CB_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/k_delta128_cb.s", .bytes = K_DELTA128_CB_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/pf_gdn_scan_h.s", .bytes = PF_GDN_SCAN_H_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/pf_conv_c.s", .bytes = PF_CONV_C_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/pf_hc_cn.s", .bytes = PF_HC_CN_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/pf_hc_silu.s", .bytes = PF_HC_SILU_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/pf_misc_ple_gate.s", .bytes = PF_MISC_PLE_GATE_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/pf_misc_ple_conv.s", .bytes = PF_MISC_PLE_CONV_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/pf_misc_rowdot.s", .bytes = PF_MISC_ROWDOT_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/pf_misc_rowcopy.s", .bytes = PF_MISC_ROWCOPY_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/pf_conv_c.s", .bytes = PF_CONV_C_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/pf_misc_ple_gate.s", .bytes = PF_MISC_PLE_GATE_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/pf_misc_ple_conv.s", .bytes = PF_MISC_PLE_CONV_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/pf_misc_rowdot.s", .bytes = PF_MISC_ROWDOT_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/pf_misc_rowcopy.s", .bytes = PF_MISC_ROWCOPY_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/k_dec_hc_comb_norm.s", .bytes = K_DEC_HC_COMB_NORM_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/pf_misc_mtp_pack.s", .bytes = PF_MISC_MTP_PACK_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/k_delta128_b4_fast.s", .bytes = K_DELTA128_B4_FAST_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/k_dec_hc_norm.s", .bytes = K_DEC_HC_NORM_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/k_delta128_b4_fast.s", .bytes = K_DELTA128_B4_FAST_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/k_hc_comb_norm.s", .bytes = K_HC_COMB_NORM_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/k_hc_norm.s", .bytes = K_HC_NORM_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/pf_misc_mtp_pack.s", .bytes = PF_MISC_MTP_PACK_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/pf_gdn_scan_hf.s", .bytes = PF_GDN_SCAN_HF_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/pf_gdn_scan_hf.s", .bytes = PF_GDN_SCAN_HF_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/k_delta128_cb_hf.s", .bytes = K_DELTA128_CB_HF_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/k_delta128_cb_hf.s", .bytes = K_DELTA128_CB_HF_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/k_delta128_b4_fast_hf.s", .bytes = K_DELTA128_B4_FAST_HF_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/k_delta128_b4_fast_hf.s", .bytes = K_DELTA128_B4_FAST_HF_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/k_delta128_b8_fast_hf.s", .bytes = K_DELTA128_B8_FAST_HF_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/k_delta128_b8_fast_hf.s", .bytes = K_DELTA128_B8_FAST_HF_GFX1201_ASM },
    };
    const pins = [_]hsaco.ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_PR104 },
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_63FD4BB },
    };
    try hsaco.verifyProvenanceTsv(&blobs, &pins, PROVENANCE_MANIFEST);

    for (0..blobs.len) |bi| {
        var mut_blobs = blobs;
        const dup = try a.dupe(u8, blobs[bi].bytes);
        defer a.free(dup);
        dup[0] ^= 0x01;
        mut_blobs[bi].bytes = dup;
        try std.testing.expectError(
            hsaco.ProvenanceError.ProvenanceSha256Mismatch,
            hsaco.verifyProvenanceTsv(&mut_blobs, &pins, PROVENANCE_MANIFEST),
        );
    }
}

test "quickgroup-rdna-recurrent: validateGdnScanDispatch refuses unpadded rows and short buffers" {
    try std.testing.expectEqual(@as(usize, 0), requiredQkvRows(0));
    try std.testing.expectEqual(@as(usize, 16), requiredQkvRows(1));
    try std.testing.expectEqual(@as(usize, 16), requiredQkvRows(16));
    try std.testing.expectEqual(@as(usize, 32), requiredQkvRows(17));

    try std.testing.expectError(GdnScanDispatchError.TokensOverflow, validateGdnScanDispatch(MAX_TOKENS + 1, std.math.maxInt(usize), std.math.maxInt(usize), STATE_ELEMS, V_HEADS, V_HEADS));
    // n_tok = 1 requires 16 padded QKV rows; 15 rows must fail closed.
    try std.testing.expectError(GdnScanDispatchError.QkvTooSmall, validateGdnScanDispatch(1, 15 * QKV_ROW_ELEMS, BA_ROW_ELEMS, STATE_ELEMS, V_HEADS, V_HEADS));
    try std.testing.expectError(GdnScanDispatchError.BaTooSmall, validateGdnScanDispatch(2, 16 * QKV_ROW_ELEMS, BA_ROW_ELEMS, STATE_ELEMS, V_HEADS, V_HEADS));
    try std.testing.expectError(GdnScanDispatchError.StateTooSmall, validateGdnScanDispatch(1, 16 * QKV_ROW_ELEMS, BA_ROW_ELEMS, STATE_ELEMS - 1, V_HEADS, V_HEADS));
    try std.testing.expectError(GdnScanDispatchError.DtBiasTooSmall, validateGdnScanDispatch(1, 16 * QKV_ROW_ELEMS, BA_ROW_ELEMS, STATE_ELEMS, V_HEADS - 1, V_HEADS));
    try std.testing.expectError(GdnScanDispatchError.SsmATooSmall, validateGdnScanDispatch(1, 16 * QKV_ROW_ELEMS, BA_ROW_ELEMS, STATE_ELEMS, V_HEADS, V_HEADS - 1));
    try validateGdnScanDispatch(0, 0, 0, STATE_ELEMS, V_HEADS, V_HEADS);
    try validateGdnScanDispatch(17, 32 * QKV_ROW_ELEMS, 17 * BA_ROW_ELEMS, STATE_ELEMS, V_HEADS, V_HEADS);
}

test "quickgroup-rdna-recurrent: pfGdnScanRef matches independent f64 Gated Delta Rule oracle across chunk boundary" {
    const a = std.testing.allocator;
    const n_tok: usize = 19; // crosses GDN_TB=16 boundary; padded to 32 rows
    const padded_rows = requiredQkvRows(@intCast(n_tok));

    const qkv = try a.alloc(f32, padded_rows * QKV_ROW_ELEMS);
    defer a.free(qkv);
    const ba = try a.alloc(f32, n_tok * BA_ROW_ELEMS);
    defer a.free(ba);
    const state = try a.alloc(f32, STATE_ELEMS);
    defer a.free(state);
    const state_f64 = try a.alloc(f64, STATE_ELEMS);
    defer a.free(state_f64);
    var dt_bias: [V_HEADS]f32 = undefined;
    var ssm_a: [V_HEADS]f32 = undefined;

    var prng = std.Random.DefaultPrng.init(0x5153_4744_4e5f_5245);
    const rng = prng.random();
    const canary: f32 = @bitCast(@as(u32, 0x7fc0_1357));
    @memset(qkv, canary);

    for (0..n_tok) |t| {
        const row = qkv[t * QKV_ROW_ELEMS ..][0..QKV_ROW_ELEMS];
        for (row) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
        for (0..V_HEADS) |hv| {
            ba[t * BA_ROW_ELEMS + hv] = (rng.float(f32) - 0.5) * 3.0; // beta
            // Exercise both softplus branches: x <= 20 and x > 20 (on hv == 3).
            ba[t * BA_ROW_ELEMS + V_HEADS + hv] = if (hv == 3 and t == 5) 25.0 else (rng.float(f32) - 0.5) * 2.0;
        }
    }
    for (0..V_HEADS) |hv| {
        dt_bias[hv] = (rng.float(f32) - 0.5) * 1.5;
        ssm_a[hv] = -0.05 - rng.float(f32) * 0.15;
    }
    for (0..STATE_ELEMS) |idx| {
        const sv: f32 = (rng.float(f32) - 0.5) * 0.1;
        state[idx] = sv;
        state_f64[idx] = @floatCast(sv);
    }

    // Save input V rows before in-place overwrite for the independent f64 oracle.
    const v_orig = try a.alloc(f32, n_tok * QKV_V_ELEMS);
    defer a.free(v_orig);
    for (0..n_tok) |t| {
        @memcpy(
            v_orig[t * QKV_V_ELEMS ..][0..QKV_V_ELEMS],
            qkv[t * QKV_ROW_ELEMS + QKV_Q_ELEMS + QKV_K_ELEMS ..][0..QKV_V_ELEMS],
        );
    }

    try pfGdnScanRef(qkv, ba, state, &dt_bias, &ssm_a, @intCast(n_tok), UnaryOracle.IEEE_FALLBACK);

    // Independent pure-f64 Gated Delta Rule oracle.
    var max_o_err: f64 = 0.0;
    var max_s_err: f64 = 0.0;
    for (0..V_HEADS) |hv| {
        const hk = hv & (K_HEADS - 1);
        const s_h = state_f64[hv * STATE_HEAD_ELEMS ..][0..STATE_HEAD_ELEMS];
        for (0..n_tok) |t| {
            const row = qkv[t * QKV_ROW_ELEMS ..][0..QKV_ROW_ELEMS];
            const q_r = row[hk * HEAD_DIM ..][0..HEAD_DIM];
            const k_r = row[QKV_Q_ELEMS + hk * HEAD_DIM ..][0..HEAD_DIM];
            const v_r = v_orig[t * QKV_V_ELEMS + hv * HEAD_DIM ..][0..HEAD_DIM];
            const got_o = row[QKV_Q_ELEMS + QKV_K_ELEMS + hv * HEAD_DIM ..][0..HEAD_DIM];

            var sq: f64 = 0.0;
            var sk: f64 = 0.0;
            for (0..HEAD_DIM) |i| {
                sq += @as(f64, q_r[i]) * @as(f64, q_r[i]);
                sk += @as(f64, k_r[i]) * @as(f64, k_r[i]);
            }
            const iq = (1.0 / @sqrt(128.0)) / @sqrt(sq + 1e-6);
            const ik = 1.0 / @sqrt(sk + 1e-6);

            const beta: f64 = @floatCast(ba[t * BA_ROW_ELEMS + hv]);
            const alpha: f64 = @floatCast(ba[t * BA_ROW_ELEMS + V_HEADS + hv]);
            const b_d = 1.0 / (1.0 + @exp(-beta));
            const x_d = @as(f64, dt_bias[hv]) + alpha;
            const sp_d = if (x_d > 20.0) x_d else @log(1.0 + @exp(x_d));
            const g_d = @exp(@as(f64, ssm_a[hv]) * sp_d);

            for (0..HEAD_DIM) |j| {
                var kv: f64 = 0.0;
                for (0..HEAD_DIM) |i| kv += (@as(f64, k_r[i]) * ik) * s_h[i * HEAD_DIM + j];
                const delta = (@as(f64, v_r[j]) - g_d * kv) * b_d;
                var o: f64 = 0.0;
                for (0..HEAD_DIM) |i| {
                    const sn = s_h[i * HEAD_DIM + j] * g_d + (@as(f64, k_r[i]) * ik) * delta;
                    s_h[i * HEAD_DIM + j] = sn;
                    o += (@as(f64, q_r[i]) * iq) * sn;
                }
                max_o_err = @max(max_o_err, @abs(@as(f64, got_o[j]) - o));
            }
        }
        const got_s = state[hv * STATE_HEAD_ELEMS ..][0..STATE_HEAD_ELEMS];
        for (0..STATE_HEAD_ELEMS) |idx| {
            max_s_err = @max(max_s_err, @abs(@as(f64, got_s[idx]) - s_h[idx]));
        }
    }

    try std.testing.expect(max_o_err < 1e-5);
    try std.testing.expect(max_s_err < 1e-5);

    // Padding rows [n_tok..padded_rows) must remain untouched canary bits.
    for (n_tok..padded_rows) |t| {
        const pad_row = qkv[t * QKV_ROW_ELEMS ..][0..QKV_ROW_ELEMS];
        for (pad_row) |v| try std.testing.expectEqual(@as(u32, 0x7fc0_1357), @as(u32, @bitCast(v)));
    }
}

test "quickgroup-rdna-recurrent: per-lane row_ror wave-sum asymmetry produces exact lane-4 qn[16] bits" {
    const a = std.testing.allocator;
    const padded_rows = requiredQkvRows(1);
    const qkv = try a.alloc(f32, padded_rows * QKV_ROW_ELEMS);
    defer a.free(qkv);
    @memset(qkv, 0.0);
    const ba = try a.alloc(f32, BA_ROW_ELEMS);
    defer a.free(ba);
    @memset(ba, 0.0);
    const state = try a.alloc(f32, STATE_ELEMS);
    defer a.free(state);
    @memset(state, 0.0);
    var dt_bias: [V_HEADS]f32 = @splat(0.0);
    var ssm_a: [V_HEADS]f32 = @splat(0.0); // g = exp(0) = 1.0, k = 0 => delta = 0 => s_new = s

    // Concrete asymmetric wave-sum input (scaled by 2 so QSCALE*rsq(EPS+sum) also differs by 1 ULP):
    //   q[0] = 2.0 (quad 0, lane 0 -> Q0 = 4.0)
    //   q[16] = 2^-11 (quad 1, lane 4 -> Q1 = 2^-22)
    //   q[32] = 2^-11 (quad 2, lane 8 -> Q2 = 2^-22)
    // Quad 0/2 lanes compute (4 + 0) + (2^-22 + 2^-22) = 4 + 2^-21 (0x4080_0001).
    // Quad 1/3 lanes (including lane 4 owning dim 16) compute (4 + 2^-22) + (2^-22 + 0) = 4.0 (0x4080_0000).
    const two_m11: f32 = @bitCast(@as(u32, 0x3a00_0000)); // 2^-11
    qkv[0] = 2.0;
    qkv[16] = two_m11;
    qkv[32] = two_m11;

    // Isolate qn[16] into o[t=0][hv=0][j=0] via state[hv=0][i=16][j=0] = 1.0.
    state[16 * HEAD_DIM + 0] = 1.0;

    try pfGdnScanRef(qkv, ba, state, &dt_bias, &ssm_a, 1, UnaryOracle.IEEE_FALLBACK);

    const got_qn16 = qkv[QKV_Q_ELEMS + QKV_K_ELEMS + 0];
    const lane4_sum: f32 = 4.0;
    const lane0_sum: f32 = @bitCast(@as(u32, 0x4080_0001)); // 4.0 + 2^-21
    const expected_lane4_qn16 = two_m11 * (QSCALE * UnaryOracle.IEEE_FALLBACK.evalF32(.rsq, EPS + lane4_sum));
    const wrong_lane0_qn16 = two_m11 * (QSCALE * UnaryOracle.IEEE_FALLBACK.evalF32(.rsq, EPS + lane0_sum));

    // Prove the lane-0 vs lane-4 outputs are strictly distinct in IEEE-754 bits, and pfGdnScanRef matches lane 4 bit-for-bit.
    try std.testing.expect(@as(u32, @bitCast(expected_lane4_qn16)) != @as(u32, @bitCast(wrong_lane0_qn16)));
    try std.testing.expectEqual(@as(u32, @bitCast(expected_lane4_qn16)), @as(u32, @bitCast(got_qn16)));
}

test "quickgroup-rdna-recurrent: delta128B8FastRef, delta128B8SparseRef rollback+replay, and delta128CbRef match decode hardware order and separate from pfGdnScanRef" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5153_4445_4c54_4138);
    const rng = prng.random();

    const qkv_src = try a.alloc(f32, 16 * QKV_ROW_ELEMS);
    defer a.free(qkv_src);
    const ba = try a.alloc(f32, 8 * BA_ROW_ELEMS);
    defer a.free(ba);
    const s_init = try a.alloc(f32, STATE_ELEMS);
    defer a.free(s_init);
    var dt_bias: [V_HEADS]f32 = undefined;
    var ssm_a: [V_HEADS]f32 = undefined;

    for (qkv_src) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
    for (ba) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (s_init) |*v| v.* = (rng.float(f32) - 0.5) * 0.1;
    for (&dt_bias) |*v| v.* = (rng.float(f32) - 0.5) * 1.0;
    for (&ssm_a) |*v| v.* = -0.05 - rng.float(f32) * 0.1;

    // 1. Run delta128B8FastRef (saves all 8 checkpoints)
    const qkv_fast = try a.dupe(f32, qkv_src);
    defer a.free(qkv_fast);
    var s_ckpts: [8][]f32 = undefined;
    for (0..8) |i| s_ckpts[i] = try a.alloc(f32, STATE_ELEMS);
    defer for (0..8) |i| a.free(s_ckpts[i]);
    try delta128B8FastRef(a, qkv_fast, ba, s_init, s_ckpts, &dt_bias, &ssm_a, UnaryOracle.IEEE_FALLBACK);

    // 2. Compare checkpoint 5 (6 tokens) against pfGdnScanRef(n_tok=6):
    //    both implement the same Gated Delta Rule mathematically (tight tolerance),
    //    while their distinct hardware reduction orders produce small ULP differences.
    const qkv_pf6 = try a.dupe(f32, qkv_src);
    defer a.free(qkv_pf6);
    const s_pf6 = try a.dupe(f32, s_init);
    defer a.free(s_pf6);
    try pfGdnScanRef(qkv_pf6, ba[0 .. 6 * BA_ROW_ELEMS], s_pf6, &dt_bias, &ssm_a, 6, UnaryOracle.IEEE_FALLBACK);
    var max_diff: f32 = 0.0;
    var diff_bits_count: usize = 0;
    for (s_pf6, s_ckpts[5]) |p, d| {
        max_diff = @max(max_diff, @abs(p - d));
        if (@as(u32, @bitCast(p)) != @as(u32, @bitCast(d))) diff_bits_count += 1;
    }
    try std.testing.expect(max_diff < 1e-5);
    try std.testing.expect(diff_bits_count > 0);

    // 3. Run delta128B8SparseRef (8 tokens -> saves S_out_3 and S_out_7), then rollback to S_out_3 and replay 2 tokens (t=4,5) -> must match S_out_5 bit-exact!
    const qkv_sparse_out = try a.alloc(f32, 8 * QKV_ROW_ELEMS);
    defer a.free(qkv_sparse_out);
    const s_sp3 = try a.alloc(f32, STATE_ELEMS);
    defer a.free(s_sp3);
    const s_sp7 = try a.alloc(f32, STATE_ELEMS);
    defer a.free(s_sp7);
    try delta128B8SparseRef(a, qkv_src, qkv_sparse_out, ba, s_init, s_sp3, s_sp7, &dt_bias, &ssm_a, 8, false, UnaryOracle.IEEE_FALLBACK);
    try std.testing.expectEqualSlices(f32, s_ckpts[3], s_sp3);
    try std.testing.expectEqualSlices(f32, s_ckpts[7], s_sp7);

    const s_replayed = try a.alloc(f32, STATE_ELEMS);
    defer a.free(s_replayed);
    try delta128B8SparseRef(
        a,
        qkv_src[4 * QKV_ROW_ELEMS ..],
        null,
        ba[4 * BA_ROW_ELEMS ..],
        s_sp3,
        null,
        s_replayed,
        &dt_bias,
        &ssm_a,
        2,
        true,
        UnaryOracle.IEEE_FALLBACK,
    );
    try std.testing.expectEqualSlices(f32, s_ckpts[5], s_replayed);

    // 4. Continuous batching delta128CbRef (2 independent slots vs 2 solo decode runs -> bit-exact)
    const qkv_cb = try a.dupe(f32, qkv_src[0 .. 2 * QKV_ROW_ELEMS]);
    defer a.free(qkv_cb);
    const cb_s0 = try a.dupe(f32, s_init);
    defer a.free(cb_s0);
    const cb_s1 = try a.dupe(f32, s_ckpts[2]); // distinct starting state for slot 1!
    defer a.free(cb_s1);
    const slots = [_][]f32{ cb_s0, cb_s1 };
    try delta128CbRef(qkv_cb, ba[0 .. 2 * BA_ROW_ELEMS], &slots, &dt_bias, &ssm_a, UnaryOracle.IEEE_FALLBACK);

    // Slot 0 started at s_init with token 0 -> must match s_ckpts[0] bit-exact
    try std.testing.expectEqualSlices(f32, s_ckpts[0], cb_s0);
    // Slot 1 started at s_ckpts[2] with token 1 -> verify against solo 1-token delta128CbRef (batch=1) bit-exact
    const qkv_solo = try a.dupe(f32, qkv_src[1 * QKV_ROW_ELEMS .. 2 * QKV_ROW_ELEMS]);
    defer a.free(qkv_solo);
    const s_solo = try a.dupe(f32, s_ckpts[2]);
    defer a.free(s_solo);
    const solo_slot = [_][]f32{s_solo};
    try delta128CbRef(qkv_solo, ba[1 * BA_ROW_ELEMS .. 2 * BA_ROW_ELEMS], &solo_slot, &dt_bias, &ssm_a, UnaryOracle.IEEE_FALLBACK);
    try std.testing.expectEqualSlices(f32, s_solo, cb_s1);
    try std.testing.expectEqualSlices(
        f32,
        qkv_solo[QKV_Q_ELEMS + QKV_K_ELEMS ..][0..QKV_V_ELEMS],
        qkv_cb[1 * QKV_ROW_ELEMS + QKV_Q_ELEMS + QKV_K_ELEMS ..][0..QKV_V_ELEMS],
    );
}

test "quickgroup-rdna-recurrent: decode hardware order separates from pfGdnScanRef on XOR lane-0 norm and g pre-multiply" {
    const a = std.testing.allocator;
    const padded_rows = requiredQkvRows(1);

    // Case A: Lane-0 broadcast XOR wave-sum norm (`hwWaveSumXorLane0`) vs `pf_gdn_scan` per-lane `row_ror`.
    // q[0] = 2.0 (Q0 = 4.0), q[16] = 2^-11 (Q1 = 2^-22), q[32] = 2^-11 (Q2 = 2^-22).
    // In decode (`hwWaveSumXorLane0`), EVERY lane (including lane 4 owning dim 16) receives lane 0's sum:
    //   ((4.0 + 2^-22) + (2^-22 + 0)) -> Wait: Q0=4.0, Q1=2^-22, Q2=2^-22, Q3=0:
    //   step ^4: Q0+Q1 = 4.0 + 2^-22 = 4.0 (rounds off), Q2+Q3 = 2^-22
    //   step ^8: (Q0+Q1)+(Q2+Q3) = 4.0 + 2^-22 = 4.0.
    // Whereas with q[0] = 2.0 (Q0=4.0), q[32] = 2^-11 (Q2=2^-22), q[48] = 2^-11 (Q3=2^-22):
    //   In decode (`hwWaveSumXorLane0`):
    //     step ^4: Q0+Q1 = 4.0, Q2+Q3 = 2^-21
    //     step ^8: (Q0+Q1)+(Q2+Q3) = 4.0 + 2^-21 (0x4080_0001) -> broadcast to ALL lanes including lane 4!
    //   In prefill (`hwWaveSumRowRor`):
    //     lane 4 (quad 1) computes (Q1+Q0)+(Q2+Q3)? Wait: row_ror:4 pairs quad 1 with quad 0 (Q1+Q0=4.0),
    //     row_ror:8 pairs with quad 3 (Q3+Q2=2^-21) -> Wait: let's place the two 2^-11 values at Q1 (q[16]) and Q2 (q[32])
    //     where lane 0 in row_ror gets (Q0+Q3)+(Q1+Q2) = 4.0 + 2^-21, while in XOR lane 0 gets (Q0+Q1)+(Q2+Q3) = 4.0!
    //     So on q[0] (lane 0): prefill gets 0x4080_0001 while decode gets 0x4080_0000!
    {
        const qkv_pf = try a.alloc(f32, padded_rows * QKV_ROW_ELEMS);
        defer a.free(qkv_pf);
        @memset(qkv_pf, 0.0);
        const two_m11: f32 = @bitCast(@as(u32, 0x3a00_0000));
        qkv_pf[0] = 2.0; // Q0 = 4.0
        qkv_pf[16] = two_m11; // Q1 = 2^-22
        qkv_pf[32] = two_m11; // Q2 = 2^-22

        const qkv_dec = try a.dupe(f32, qkv_pf[0..QKV_ROW_ELEMS]);
        defer a.free(qkv_dec);
        const ba = try a.alloc(f32, BA_ROW_ELEMS);
        defer a.free(ba);
        @memset(ba, 0.0);
        const s_pf = try a.alloc(f32, STATE_ELEMS);
        defer a.free(s_pf);
        @memset(s_pf, 0.0);
        s_pf[0 * HEAD_DIM + 0] = 1.0; // isolate qn[0] into o[hv=0][j=0]
        const s_dec = try a.dupe(f32, s_pf);
        defer a.free(s_dec);
        var dt_bias: [V_HEADS]f32 = @splat(0.0);
        var ssm_a: [V_HEADS]f32 = @splat(0.0); // g = 1.0, k = 0 => delta = 0

        try pfGdnScanRef(qkv_pf, ba, s_pf, &dt_bias, &ssm_a, 1, UnaryOracle.IEEE_FALLBACK);
        const slots = [_][]f32{s_dec};
        try delta128CbRef(qkv_dec, ba, &slots, &dt_bias, &ssm_a, UnaryOracle.IEEE_FALLBACK);

        const pf_qn0 = qkv_pf[QKV_Q_ELEMS + QKV_K_ELEMS + 0];
        const dec_qn0 = qkv_dec[QKV_Q_ELEMS + QKV_K_ELEMS + 0];
        const want_dec_qn0 = 2.0 * (QSCALE * UnaryOracle.IEEE_FALLBACK.evalF32(.rsq, EPS + 4.0));
        const want_pf_qn0 = 2.0 * (QSCALE * UnaryOracle.IEEE_FALLBACK.evalF32(.rsq, EPS + @as(f32, @bitCast(@as(u32, 0x4080_0001)))));
        try std.testing.expect(@as(u32, @bitCast(want_dec_qn0)) != @as(u32, @bitCast(want_pf_qn0)));
        try std.testing.expectEqual(@as(u32, @bitCast(want_pf_qn0)), @as(u32, @bitCast(pf_qn0)));
        try std.testing.expectEqual(@as(u32, @bitCast(want_dec_qn0)), @as(u32, @bitCast(dec_qn0)));
    }

    // Case B: Pure gate pre-multiply (`kv = kn[0]*(g*s0)`) vs prefill deferred multiply (`(kn[0]*s0)*g`).
    // Single active row i=0, j=0 with k[0]=1.0 so both norm trees produce identical kn[0] and
    // the ONLY difference between prefill and decode is pre-multiplying state by g before kv.
    // Exact IEEE-754 result: s_pf[0] = 0x3ec07fd6 vs s_dec[0] = 0x3ec07fd5 (1 ULP = 2.98e-8).
    {
        const qkv_pf = try a.alloc(f32, padded_rows * QKV_ROW_ELEMS);
        defer a.free(qkv_pf);
        @memset(qkv_pf, 0.0);
        qkv_pf[0] = 1.0; // q[0]
        qkv_pf[QKV_Q_ELEMS + 0] = 1.0; // k[0]
        qkv_pf[QKV_Q_ELEMS + QKV_K_ELEMS + 0] = 0.25; // v[0]

        const qkv_dec = try a.dupe(f32, qkv_pf[0..QKV_ROW_ELEMS]);
        defer a.free(qkv_dec);
        const ba = try a.alloc(f32, BA_ROW_ELEMS);
        defer a.free(ba);
        @memset(ba, 0.0);
        ba[0] = 0.37; // beta -> b_val
        ba[V_HEADS + 0] = 0.73; // alpha
        var dt_bias: [V_HEADS]f32 = @splat(0.19);
        var ssm_a: [V_HEADS]f32 = @splat(-0.31);

        const s_pf = try a.alloc(f32, STATE_ELEMS);
        defer a.free(s_pf);
        @memset(s_pf, 0.0);
        s_pf[0 * HEAD_DIM + 0] = @bitCast(@as(u32, 0x3f52_f1aa)); // 0.824f
        const s_dec = try a.dupe(f32, s_pf);
        defer a.free(s_dec);

        try pfGdnScanRef(qkv_pf, ba, s_pf, &dt_bias, &ssm_a, 1, UnaryOracle.IEEE_FALLBACK);
        const slots = [_][]f32{s_dec};
        try delta128CbRef(qkv_dec, ba, &slots, &dt_bias, &ssm_a, UnaryOracle.IEEE_FALLBACK);

        const pf_s0 = s_pf[0];
        const dec_s0 = s_dec[0];
        // Strictly distinct by 1 ULP due solely to g pre-multiply before kv.
        try std.testing.expect(@abs(pf_s0 - dec_s0) < 1e-6);
        try std.testing.expect(@as(u32, @bitCast(pf_s0)) != @as(u32, @bitCast(dec_s0)));
    }
}

test "quickgroup-rdna-recurrent: Wave 1B launch validators enforce n_tok <= 2048, ceil16 QKVZ padding, scratch, and mode bounds" {
    const big = std.math.maxInt(usize);
    try validatePfGdnScanHDispatch(2048, big, big, STATE_ELEMS, 3 * QKV_ROW_ELEMS, 4 * QKV_ROW_ELEMS, GDN_SCAN_H_QK_SCRATCH_BYTES, big);
    try std.testing.expectError(PfAuxDispatchError.ZeroTokens, validatePfGdnScanHDispatch(0, big, big, big, big, big, big, big));
    try std.testing.expectError(PfAuxDispatchError.TokensOverflow, validatePfGdnScanHDispatch(2049, big, big, big, big, big, big, big));
    try std.testing.expectError(PfAuxDispatchError.QkvzTooSmall, validatePfGdnScanHDispatch(1, 15 * GDN_SCAN_H_QKVZ_ROW_F16_ELEMS, big, big, big, big, big, big));
    try std.testing.expectError(PfAuxDispatchError.ScratchTooSmall, validatePfGdnScanHDispatch(1, 16 * GDN_SCAN_H_QKVZ_ROW_F16_ELEMS, big, big, big, big, GDN_SCAN_H_QK_SCRATCH_BYTES - 1, big));
    try validatePfConvCDispatch(1, 2, 3 * QKV_ROW_ELEMS);
    try std.testing.expectError(PfAuxDispatchError.InvalidMode, validatePfConvCDispatch(1, 3, 3 * QKV_ROW_ELEMS));
    try validatePfMiscPleConvDispatch(1, 1, 9 * QKV_ROW_ELEMS);
    try std.testing.expectError(PfAuxDispatchError.InvalidMode, validatePfMiscPleConvDispatch(1, 2, 9 * QKV_ROW_ELEMS));
}
