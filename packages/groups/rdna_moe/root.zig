// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-rdna-moe` — Native AMD RDNA assembly MoE kernels (#207).
//!
//! Covers Qwen4 grouped prefill MoE (`C <= 512`, 256 experts, top-8 routing, exact dynamic
//! M-tile worklists for `BM=16` and `BM=32`): `pf_gemm_moe_group_c512`,
//! `pf_gemm_moe_gu_{iq4xs,q4k,q5k}_c512`, `pf_gemm_moe_dn_{q5k,q6k}_c512`, and
//! `pf_gemm_moe_combine`, for `gfx1151` (Strix Halo, RDNA 3.5) and `gfx1201` (RDNA 4).

const std = @import("std");
const common_header = @import("quickgroup_common_header");
const common = @import("quickgroup_common");
const qf = @import("quickformats");
const rdna_routing = @import("quickgroup_fusion").rdna_routing_ref;

pub const hsaco = common.hsaco_validator;

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const ASM_CONTRACTS_MANIFEST: []const u8 = @embedFile("asm_contracts.tsv");
pub const PROVENANCE_MANIFEST: []const u8 = @embedFile("PROVENANCE.tsv");
pub const NOTICE_TEXT: []const u8 = @embedFile("NOTICE");

pub const PIN_PLASM_PR104: []const u8 = "03a86340fd07f29eeaeb0d4f21139b60143998b2";
pub const PIN_PLASM_63FD4BB: []const u8 = "63fd4bb1407148209e4ceb8939e872fa95b6218f";
pub const PIN_QUICKSILVER_HINT_W256: []const u8 = "f3fd5bf4b244f0250add91c52fb022a7e2746088";
pub const MAX_PREFILL_CHUNK: u32 = 512;
pub const MAX_PREFILL_MOE_CHUNK: u32 = 8192;
pub const MAX_PREFILL_MOE_ROUTE_CHUNK: u32 = 16384;
pub const NUM_EXPERTS: usize = 256;
pub const TOP_K_EXPERTS: usize = 8;
pub const HIDDEN_DIM: usize = 2048;
pub const EXPERT_FFN_DIM: usize = 512;

/// `einfo` buffer layout written by `pf_gemm_moe_group_c512` (0x10000 B = 16384 u32s):
///   +0x0000: `{ u32 off, u32 cnt }[256]` (u32 indices `0..512`)
///   +0x0800: `u32 n_tiles_16` (u32 index `512`)
///   +0x0804: `u32 n_tiles_32` (u32 index `513`)
///   +0x1000: `tiles_16[n_tiles_16]` (`{ u32 e, u32 row0, u32 R, u32 0 }`, starting at u32 index `1024`)
///   +0x3000: `tiles_32[n_tiles_32]` (`{ u32 e, u32 row0, u32 R, u32 0 }`, starting at u32 index `3072`)
pub const EINFO_BYTES: usize = 0x10000;
pub const EINFO_U32_LEN: usize = EINFO_BYTES / 4;
pub const EINFO_NTILES16_U32_OFF: usize = 0x0800 / 4;
pub const EINFO_NTILES32_U32_OFF: usize = 0x0804 / 4;
pub const EINFO_TILES16_U32_OFF: usize = 0x1000 / 4;
pub const EINFO_TILES32_U32_OFF: usize = 0x3000 / 4;

/// 56-byte kernarg ABI for `pf_gemm_moe_group_c512`.
pub const PfMoeGroupKernarg = extern struct {
    topk_ids_ptr: u64,
    topk_w_ptr: u64,
    c: u32,
    pad: u32 = 0,
    einfo_ptr: u64,
    slot_tok_ptr: u64,
    slot_w_ptr: u64,
    tok_slot_ptr: u64,
};

/// 56-byte kernarg ABI for `pf_gemm_moe_gu_{iq4xs,q4k,q5k}_c512`.
pub const PfMoeGuKernarg = extern struct {
    x_ptr: u64,
    c: u32,
    pad: u32 = 0,
    wgate_ptr: u64,
    wup_ptr: u64,
    h_ptr: u64,
    einfo_ptr: u64,
    slot_tok_ptr: u64,
};

/// 48-byte kernarg ABI for `pf_gemm_moe_dn_{q5k,q6k}_c512`.
pub const PfMoeDnKernarg = extern struct {
    h_ptr: u64,
    c: u32,
    pad: u32 = 0,
    wdown_ptr: u64,
    ypair_ptr: u64,
    einfo_ptr: u64,
    slot_w_ptr: u64,
};

/// 24-byte kernarg ABI for `pf_gemm_moe_combine`.
pub const PfMoeCombineKernarg = extern struct {
    out_ptr: u64,
    ypair_ptr: u64,
    tok_slot_ptr: u64,
};

/// 32-byte kernarg ABI for `pf_moe_topk` (`ROCm/plasm` `63fd4bb`, `gen_pf_route.py`, `1 <= C <= 16384`).
pub const PfMoeTopkKernarg = extern struct {
    topk_ids_ptr: u64,
    topk_w_ptr: u64,
    logits_ptr: u64,
    c: u32,
    pad: u32 = 0,
};

/// 56-byte kernarg ABI for `k_dec_router_dedup` (`ROCm/plasm` `63fd4bb`, `gfx1151`, `1 <= n_tok <= 4`).
/// Computes wave32 softmax + top-8 + renormalization + optional first-appearance dedup into `uniq_*[48]`
/// (when `uniq_ids_ptr != 0`, unused slots `n_uniq..47` are filled with `(0xFFFFFFFF, 0, 0)`).
pub const DecRouterDedupKernarg = extern struct {
    topk_ids_ptr: u64,
    topk_w_ptr: u64,
    logits_ptr: u64,
    uniq_ids_ptr: u64,
    uniq_mask_ptr: u64,
    uniq_slots_ptr: u64,
    n_tok: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(PfMoeGroupKernarg) != 56) @compileError("PfMoeGroupKernarg must be 56 bytes");
    if (@offsetOf(PfMoeGroupKernarg, "c") != 0x10) @compileError("c offset mismatch");
    if (@offsetOf(PfMoeGroupKernarg, "einfo_ptr") != 0x18) @compileError("einfo_ptr offset mismatch");
    if (@offsetOf(PfMoeGroupKernarg, "tok_slot_ptr") != 0x30) @compileError("tok_slot_ptr offset mismatch");

    if (@sizeOf(PfMoeGuKernarg) != 56) @compileError("PfMoeGuKernarg must be 56 bytes");
    if (@offsetOf(PfMoeGuKernarg, "wgate_ptr") != 0x10) @compileError("wgate_ptr offset mismatch");
    if (@offsetOf(PfMoeGuKernarg, "slot_tok_ptr") != 0x30) @compileError("slot_tok_ptr offset mismatch");

    if (@sizeOf(PfMoeDnKernarg) != 48) @compileError("PfMoeDnKernarg must be 48 bytes");
    if (@offsetOf(PfMoeDnKernarg, "wdown_ptr") != 0x10) @compileError("wdown_ptr offset mismatch");
    if (@offsetOf(PfMoeDnKernarg, "slot_w_ptr") != 0x28) @compileError("slot_w_ptr offset mismatch");

    if (@sizeOf(PfMoeCombineKernarg) != 24) @compileError("PfMoeCombineKernarg must be 24 bytes");
    if (@offsetOf(PfMoeCombineKernarg, "ypair_ptr") != 0x08) @compileError("ypair_ptr offset mismatch");
    if (@offsetOf(PfMoeCombineKernarg, "tok_slot_ptr") != 0x10) @compileError("tok_slot_ptr offset mismatch");

    if (@sizeOf(PfMoeTopkKernarg) != 32) @compileError("PfMoeTopkKernarg must be 32 bytes");
    if (@offsetOf(PfMoeTopkKernarg, "topk_w_ptr") != 0x08) @compileError("topk_w_ptr offset mismatch");
    if (@offsetOf(PfMoeTopkKernarg, "logits_ptr") != 0x10) @compileError("logits_ptr offset mismatch");
    if (@offsetOf(PfMoeTopkKernarg, "c") != 0x18) @compileError("topk c offset mismatch");

    if (@sizeOf(DecRouterDedupKernarg) != 56) @compileError("DecRouterDedupKernarg must be 56 bytes");
    if (@offsetOf(DecRouterDedupKernarg, "uniq_ids_ptr") != 0x18) @compileError("uniq_ids_ptr offset mismatch");
    if (@offsetOf(DecRouterDedupKernarg, "n_tok") != 0x30) @compileError("n_tok offset mismatch");
}

pub const MoeKernelSpec = struct {
    entry: []const u8,
    kernarg_bytes: u32,
    workgroup_size: u16,
    weight_fmt: ?qf.QuantFormat,
    gfx1151_rel: []const u8,
    gfx1201_rel: []const u8,
    gfx1151_asm: []const u8,
    gfx1201_asm: []const u8,
};

pub const PREFILL_MOE_SPECS = [_]MoeKernelSpec{
    .{
        .entry = "pf_gemm_moe_combine",
        .kernarg_bytes = 24,
        .workgroup_size = 256,
        .weight_fmt = null,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_moe_combine.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_moe_combine.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_moe_combine.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_moe_combine.s"),
    },
    .{
        .entry = "pf_gemm_moe_dn_q5k_c512",
        .kernarg_bytes = 48,
        .workgroup_size = 128,
        .weight_fmt = .gguf_q5_k,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_moe_dn_q5k_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_moe_dn_q5k_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_moe_dn_q5k_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_moe_dn_q5k_c512.s"),
    },
    .{
        .entry = "pf_gemm_moe_dn_q6k_c512",
        .kernarg_bytes = 48,
        .workgroup_size = 128,
        .weight_fmt = .gguf_q6_k,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_moe_dn_q6k_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_moe_dn_q6k_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_moe_dn_q6k_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_moe_dn_q6k_c512.s"),
    },
    .{
        .entry = "pf_gemm_moe_group_c512",
        .kernarg_bytes = 56,
        .workgroup_size = 1024,
        .weight_fmt = null,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_moe_group_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_moe_group_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_moe_group_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_moe_group_c512.s"),
    },
    .{
        .entry = "pf_gemm_moe_gu_iq4xs_c512",
        .kernarg_bytes = 56,
        .workgroup_size = 128,
        .weight_fmt = .gguf_iq4_xs,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_moe_gu_iq4xs_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_moe_gu_iq4xs_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_moe_gu_iq4xs_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_moe_gu_iq4xs_c512.s"),
    },
    .{
        .entry = "pf_gemm_moe_gu_q4k_c512",
        .kernarg_bytes = 56,
        .workgroup_size = 128,
        .weight_fmt = .gguf_q4_k,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_moe_gu_q4k_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_moe_gu_q4k_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_moe_gu_q4k_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_moe_gu_q4k_c512.s"),
    },
    .{
        .entry = "pf_gemm_moe_gu_q5k_c512",
        .kernarg_bytes = 56,
        .workgroup_size = 128,
        .weight_fmt = .gguf_q5_k,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_moe_gu_q5k_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_moe_gu_q5k_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_moe_gu_q5k_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_moe_gu_q5k_c512.s"),
    },
};

pub const MoeSingleChipSpec = struct {
    entry: []const u8,
    kernarg_bytes: u32,
    workgroup_size: u16,
    grid_wg: u32, // 0 => dynamic grid = C
    weight_fmt: ?qf.QuantFormat,
    yf16: bool = false,
    rel_path: []const u8,
    asm_src: []const u8,
};

/// Modern `ROCm/plasm` `63fd4bb` FP16 WMMA MoE kernels (`gfx1151`, supports `PF_MOE_C <= 8192`):
/// `hgu` emits FP16 sigma-order `H [C*8][512]`, `hdn` consumes `H` -> F32 or saturated F16 `Ypair`,
/// and `pf_gemm_moe_combine_h` reduces F16 `Ypair` in ascending `j = 0..7` order into F32 `out`.
pub const PREFILL_MOE_H16_SPECS = [_]MoeSingleChipSpec{
    .{ .entry = "pf_gemm_moe_hgu_iq4xs_c2048", .kernarg_bytes = 56, .workgroup_size = 128, .grid_wg = 2048, .weight_fmt = .gguf_iq4_xs, .rel_path = "kernels/gfx1151/pf_gemm_moe_hgu_iq4xs_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_moe_hgu_iq4xs_c2048.s") },
    .{ .entry = "pf_gemm_moe_hgu_q4k_c2048", .kernarg_bytes = 56, .workgroup_size = 128, .grid_wg = 2048, .weight_fmt = .gguf_q4_k, .rel_path = "kernels/gfx1151/pf_gemm_moe_hgu_q4k_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_moe_hgu_q4k_c2048.s") },
    .{ .entry = "pf_gemm_moe_hgu_q5k_c2048", .kernarg_bytes = 56, .workgroup_size = 128, .grid_wg = 2048, .weight_fmt = .gguf_q5_k, .rel_path = "kernels/gfx1151/pf_gemm_moe_hgu_q5k_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_moe_hgu_q5k_c2048.s") },
    .{ .entry = "pf_gemm_moe_hdn_q5k_y16_c2048", .kernarg_bytes = 48, .workgroup_size = 128, .grid_wg = 4096, .weight_fmt = .gguf_q5_k, .yf16 = true, .rel_path = "kernels/gfx1151/pf_gemm_moe_hdn_q5k_y16_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_moe_hdn_q5k_y16_c2048.s") },
    .{ .entry = "pf_gemm_moe_hdn_q6k_y16_c2048", .kernarg_bytes = 48, .workgroup_size = 128, .grid_wg = 4096, .weight_fmt = .gguf_q6_k, .yf16 = true, .rel_path = "kernels/gfx1151/pf_gemm_moe_hdn_q6k_y16_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_moe_hdn_q6k_y16_c2048.s") },
    .{ .entry = "pf_gemm_moe_combine_h", .kernarg_bytes = 24, .workgroup_size = 256, .grid_wg = 0, .weight_fmt = null, .yf16 = true, .rel_path = "kernels/gfx1151/pf_gemm_moe_combine_h.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_moe_combine_h.s") },
};

pub const HintW256MoeSpec = struct {
    entry: []const u8,
    bits: u8,
    kernarg_bytes: u32,
    lds_bytes: u32,
    workgroup_size: u16,
    rel_path: []const u8,
    asm_src: []const u8,
};

/// Hand-written `gfx1151` wave-tile INT8 WMMA grouped MoE HINT2-8 kernels (`tg=256`, `BM=128, BN=128, BK=64`,
/// 32 KiB double-buffered XOR-swizzled LDS -> 2 WGs/WGP, 0-ULP `I8-H256-B256F` & `v_fma_mixlo_f16` y16).
pub const HINT_W256_MOE_SPECS = [_]HintW256MoeSpec{
    .{ .entry = "qs_rdna_hint_moe_gu_wmma_b2_i8_w256", .bits = 2, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b2_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b2_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b2_i8_w256", .bits = 2, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b2_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b2_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b2_y16_w256", .bits = 2, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b2_y16_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b2_y16_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_gu_wmma_b3_i8_w256", .bits = 3, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b3_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b3_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b3_i8_w256", .bits = 3, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b3_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b3_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b3_y16_w256", .bits = 3, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b3_y16_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b3_y16_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_gu_wmma_b4_i8_w256", .bits = 4, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b4_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b4_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b4_i8_w256", .bits = 4, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b4_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b4_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b4_y16_w256", .bits = 4, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b4_y16_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b4_y16_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_gu_wmma_b5_i8_w256", .bits = 5, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b5_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b5_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b5_i8_w256", .bits = 5, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b5_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b5_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b5_y16_w256", .bits = 5, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b5_y16_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b5_y16_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_gu_wmma_b6_i8_w256", .bits = 6, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b6_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b6_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b6_i8_w256", .bits = 6, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b6_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b6_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b6_y16_w256", .bits = 6, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b6_y16_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b6_y16_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_gu_wmma_b8_i8_w256", .bits = 8, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b8_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_gu_wmma_b8_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b8_i8_w256", .bits = 8, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b8_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b8_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_moe_dn_wmma_b8_y16_w256", .bits = 8, .kernarg_bytes = 88, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b8_y16_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_moe_dn_wmma_b8_y16_w256.s") },
};

pub const MoeRouteSingleChipSpec = struct {
    entry: []const u8,
    kernarg_bytes: u32,
    lds_bytes: u32,
    workgroup_size: u16,
    /// `1` for `pf_moe_group`; `0` for `pf_moe_topk` (`ceil(C / 8)` WGs).
    fixed_grid_wg: u32,
    max_chunk: u32,
    rel_path: []const u8,
    asm_src: []const u8,
};

/// Modern `ROCm/plasm` `63fd4bb` chunked-prefill MoE routing kernels (`gfx1151`, `1 <= C <= 16384`):
/// `pf_moe_topk` computes wave32 softmax + top-8 + renormalization; `pf_moe_group` deterministically
/// groups `(token, expert)` pairs in ascending token order with zero global atomics.
pub const PREFILL_MOE_ROUTE_SPECS = [_]MoeRouteSingleChipSpec{
    .{ .entry = "pf_moe_group", .kernarg_bytes = 56, .lds_bytes = 53248, .workgroup_size = 1024, .fixed_grid_wg = 1, .max_chunk = MAX_PREFILL_MOE_ROUTE_CHUNK, .rel_path = "kernels/gfx1151/pf_moe_group.s", .asm_src = @embedFile("kernels/gfx1151/pf_moe_group.s") },
    .{ .entry = "pf_moe_topk", .kernarg_bytes = 32, .lds_bytes = 0, .workgroup_size = 256, .fixed_grid_wg = 0, .max_chunk = MAX_PREFILL_MOE_ROUTE_CHUNK, .rel_path = "kernels/gfx1151/pf_moe_topk.s", .asm_src = @embedFile("kernels/gfx1151/pf_moe_topk.s") },
    .{ .entry = "k_dec_router_dedup", .kernarg_bytes = 56, .lds_bytes = 128, .workgroup_size = 128, .fixed_grid_wg = 1, .max_chunk = 4, .rel_path = "kernels/gfx1151/k_dec_router_dedup.s", .asm_src = @embedFile("kernels/gfx1151/k_dec_router_dedup.s") },
    .{ .entry = "k_router_dedup_b8", .kernarg_bytes = 56, .lds_bytes = 256, .workgroup_size = 256, .fixed_grid_wg = 1, .max_chunk = 8, .rel_path = "kernels/gfx1151/k_router_dedup_b8.s", .asm_src = @embedFile("kernels/gfx1151/k_router_dedup_b8.s") },
    .{ .entry = "k_router_dedup_b8", .kernarg_bytes = 56, .lds_bytes = 256, .workgroup_size = 256, .fixed_grid_wg = 1, .max_chunk = 8, .rel_path = "kernels/gfx1201/k_router_dedup_b8.s", .asm_src = @embedFile("kernels/gfx1201/k_router_dedup_b8.s") },
};

/// Maximum unique experts across a B=8, K=8 decode step (`8 * 8 = 64`).
pub const MAX_DECODE_UNIQUE_EXPERTS: usize = 64;
/// Sentinel value in `uniq_ids[u]` marking unused entries beyond `n_uniq`.
pub const DECODE_UNIQ_SENTINEL: u32 = 0xFFFF_FFFF;

/// 64-byte kernarg ABI for `k_moe_gu_{iq4xs,q4k,q5k}_b8_sr` (FP32 out) and `*_b8_sr_q8` (Q8_1 out).
///
/// Deduplication worklist (built once per layer by `qs_fusion_moe_dedup_u32` / `rdna_routing_ref.moeDedup`):
///   - `uniq_ids [64] u32`: unique expert IDs sorted ascending (`0xFFFF_FFFF` sentinel for unused slots),
///     emitted by the single-owner dedup kernel `qs_fusion_moe_dedup_u32` (`rdna_routing_ref.moeDedup`).
///   - `uniq_mask [64] u32`: 8-bit bitmask of active tokens `t in 0..7` routing to unique expert `u`.
///   - `uniq_slots [64] u32`: packed 4-bit nibble map per unique expert `u`, where
///     `slot(t) = (uniq_slots[u] >> (4 * t)) & 7` (loaded via `s_load_b32 s41, uniq_slots + u*4`).
/// Each unique expert weight is read ONCE and scattered to `(tok, slot(tok))`.
pub const DecodeMoeGuB8SrKernarg = extern struct {
    /// `+0x00`: output buffer `[B, 8, N]` — FP32 for `*_b8_sr`, Q8_1 F32 (40 B/32 elems) for `*_b8_sr_q8`.
    out_base: u64,
    /// `+0x08`: packed gate expert weights `[E, N, K]` (IQ4_XS, Q4_K, or Q5_K), expert stride `exp_stride` bytes.
    w_gate: u64,
    /// `+0x10`: packed up expert weights `[E, N, K]`, expert stride `exp_stride` bytes.
    w_up: u64,
    /// `+0x18`: Q8_1 F32 input activations `[B, K]` (stride `2560` B/tok for `K = 2048`).
    x_q8_base: u64,
    /// `+0x20`: dedup unique expert IDs `[64] u32` (`DECODE_UNIQ_SENTINEL` for unused entries).
    uniq_ids: u64,
    /// `+0x28`: dedup active-token bitmask `[64] u32` (bit `t` set iff token `t` routes to `uniq_ids[u]`).
    uniq_mask: u64,
    /// `+0x30`: dedup packed 4-bit nibble slot map `[64] u32` (`slot(t) = (uniq_slots[u] >> (4*t)) & 7`).
    uniq_slots: u64,
    /// `+0x38`: hidden dimension `K` (multiple of 256; `s38` -> `s12 = K >> 8` superblocks, `s42 = K >> 10`).
    k: u32,
    /// `+0x3C`: byte stride between consecutive experts in `w_gate` and `w_up` (`s39`, e.g. `512 * row_bytes`).
    exp_stride: u32,
};

/// 64-byte kernarg ABI for `k_moe_dn_{q5k,q6k}_b8_pipe` (2x double-buffered pipelined decode MoE down).
/// Uses the exact same `(uniq_ids, uniq_mask, uniq_slots)` dedup worklist as `DecodeMoeGuB8SrKernarg`,
/// reads each unique expert's down weight ONCE across its active tokens, multiplies by `topk_w[t, slot]`,
/// and accumulates the weighted sum over all 8 experts into `out_base [B, M]`.
pub const DecodeMoeDnB8PipeKernarg = extern struct {
    /// `+0x00`: FP32 combined MoE output `[B, M]` (`M = 2048`, stride `8192` B/tok).
    out_base: u64,
    /// `+0x08`: packed down expert weights `[E, M, N]` (Q5_K or Q6_K), expert stride `exp_stride` bytes.
    w_down: u64,
    /// `+0x10`: Q8_1 F32 hidden activations `[B, 8, N]` emitted by `k_moe_gu_*_b8_sr_q8`.
    x_q8_base: u64,
    /// `+0x18`: FP32 renormalized routing weights `topk_w [B, 8]`.
    topk_w: u64,
    /// `+0x20`: dedup unique expert IDs `[64] u32` (`DECODE_UNIQ_SENTINEL` for unused entries).
    uniq_ids: u64,
    /// `+0x28`: dedup active-token bitmask `[64] u32`.
    uniq_mask: u64,
    /// `+0x30`: dedup packed 4-bit nibble slot map `[64] u32` (`slot(t) = (uniq_slots[u] >> (4*t)) & 7`).
    uniq_slots: u64,
    /// `+0x38`: byte stride between consecutive experts in `w_down` (`s34`, e.g. `2048 * row_bytes`).
    exp_stride: u32,
    /// `+0x3C`: reserved zero padding to 64 bytes (ignored by `k_moe_dn_*_b8_pipe`).
    reserved: u32 = 0,
};

pub const DecodeMoeKernargKind = enum {
    gu_b8_sr,
    dn_b8_pipe,

    pub fn byteSize(self: DecodeMoeKernargKind) u32 {
        return switch (self) {
            .gu_b8_sr => @sizeOf(DecodeMoeGuB8SrKernarg),
            .dn_b8_pipe => @sizeOf(DecodeMoeDnB8PipeKernarg),
        };
    }
};

pub const DecodeMoeSpec = struct {
    entry: []const u8,
    kernarg_kind: DecodeMoeKernargKind,
    kernarg_bytes: u32,
    lds_bytes: u32,
    wg_size: u16,
    oracle: []const u8,
    gfx1151_rel: []const u8,
    gfx1201_rel: []const u8,
    gfx1151_asm: []const u8,
    gfx1201_asm: []const u8,
};

pub const DECODE_MOE_SPECS = [_]DecodeMoeSpec{
    .{ .entry = "k_moe_gu_iq4xs_b8_sr", .kernarg_kind = .gu_b8_sr, .kernarg_bytes = 64, .lds_bytes = 1024, .wg_size = 256, .oracle = "decodeMoeGuB8SrRef(.gguf_iq4_xs, f32)", .gfx1151_rel = "kernels/gfx1151/k_moe_gu_iq4xs_b8_sr.s", .gfx1201_rel = "kernels/gfx1201/k_moe_gu_iq4xs_b8_sr.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_moe_gu_iq4xs_b8_sr.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_moe_gu_iq4xs_b8_sr.s") },
    .{ .entry = "k_moe_gu_q4k_b8_sr", .kernarg_kind = .gu_b8_sr, .kernarg_bytes = 64, .lds_bytes = 1024, .wg_size = 256, .oracle = "decodeMoeGuB8SrRef(.gguf_q4_k, f32)", .gfx1151_rel = "kernels/gfx1151/k_moe_gu_q4k_b8_sr.s", .gfx1201_rel = "kernels/gfx1201/k_moe_gu_q4k_b8_sr.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_moe_gu_q4k_b8_sr.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_moe_gu_q4k_b8_sr.s") },
    .{ .entry = "k_moe_gu_q5k_b8_sr", .kernarg_kind = .gu_b8_sr, .kernarg_bytes = 64, .lds_bytes = 1024, .wg_size = 256, .oracle = "decodeMoeGuB8SrRef(.gguf_q5_k, f32)", .gfx1151_rel = "kernels/gfx1151/k_moe_gu_q5k_b8_sr.s", .gfx1201_rel = "kernels/gfx1201/k_moe_gu_q5k_b8_sr.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_moe_gu_q5k_b8_sr.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_moe_gu_q5k_b8_sr.s") },
    .{ .entry = "k_moe_gu_iq4xs_b8_sr_q8", .kernarg_kind = .gu_b8_sr, .kernarg_bytes = 64, .lds_bytes = 1024, .wg_size = 256, .oracle = "decodeMoeGuB8SrRef(.gguf_iq4_xs, q8_1)", .gfx1151_rel = "kernels/gfx1151/k_moe_gu_iq4xs_b8_sr_q8.s", .gfx1201_rel = "kernels/gfx1201/k_moe_gu_iq4xs_b8_sr_q8.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_moe_gu_iq4xs_b8_sr_q8.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_moe_gu_iq4xs_b8_sr_q8.s") },
    .{ .entry = "k_moe_gu_q4k_b8_sr_q8", .kernarg_kind = .gu_b8_sr, .kernarg_bytes = 64, .lds_bytes = 1024, .wg_size = 256, .oracle = "decodeMoeGuB8SrRef(.gguf_q4_k, q8_1)", .gfx1151_rel = "kernels/gfx1151/k_moe_gu_q4k_b8_sr_q8.s", .gfx1201_rel = "kernels/gfx1201/k_moe_gu_q4k_b8_sr_q8.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_moe_gu_q4k_b8_sr_q8.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_moe_gu_q4k_b8_sr_q8.s") },
    .{ .entry = "k_moe_gu_q5k_b8_sr_q8", .kernarg_kind = .gu_b8_sr, .kernarg_bytes = 64, .lds_bytes = 1024, .wg_size = 256, .oracle = "decodeMoeGuB8SrRef(.gguf_q5_k, q8_1)", .gfx1151_rel = "kernels/gfx1151/k_moe_gu_q5k_b8_sr_q8.s", .gfx1201_rel = "kernels/gfx1201/k_moe_gu_q5k_b8_sr_q8.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_moe_gu_q5k_b8_sr_q8.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_moe_gu_q5k_b8_sr_q8.s") },
    .{ .entry = "k_moe_dn_q5k_b8_pipe", .kernarg_kind = .dn_b8_pipe, .kernarg_bytes = 64, .lds_bytes = 0, .wg_size = 32, .oracle = "decodeMoeDnB8PipeRef(.gguf_q5_k)", .gfx1151_rel = "kernels/gfx1151/k_moe_dn_q5k_b8_pipe.s", .gfx1201_rel = "kernels/gfx1201/k_moe_dn_q5k_b8_pipe.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_moe_dn_q5k_b8_pipe.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_moe_dn_q5k_b8_pipe.s") },
    .{ .entry = "k_moe_dn_q6k_b8_pipe", .kernarg_kind = .dn_b8_pipe, .kernarg_bytes = 64, .lds_bytes = 0, .wg_size = 32, .oracle = "decodeMoeDnB8PipeRef(.gguf_q6_k)", .gfx1151_rel = "kernels/gfx1151/k_moe_dn_q6k_b8_pipe.s", .gfx1201_rel = "kernels/gfx1201/k_moe_dn_q6k_b8_pipe.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_moe_dn_q6k_b8_pipe.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_moe_dn_q6k_b8_pipe.s") },
};

comptime {
    @setEvalBranchQuota(10_000_000);
    if (@sizeOf(DecodeMoeGuB8SrKernarg) != 64) @compileError("DecodeMoeGuB8SrKernarg must be 64 bytes");
    if (@offsetOf(DecodeMoeGuB8SrKernarg, "k") != 0x38) @compileError("gu k offset mismatch");
    if (@offsetOf(DecodeMoeGuB8SrKernarg, "exp_stride") != 0x3C) @compileError("gu exp_stride offset mismatch");
    if (@sizeOf(DecodeMoeDnB8PipeKernarg) != 64) @compileError("DecodeMoeDnB8PipeKernarg must be 64 bytes");
    if (@offsetOf(DecodeMoeDnB8PipeKernarg, "exp_stride") != 0x38) @compileError("dn exp_stride offset mismatch");
    const all_contracts = hsaco.parseAsmContractsComptime(ASM_CONTRACTS_MANIFEST);
    for (PREFILL_MOE_SPECS) |spec| {
        const c11 = hsaco.findAsmContractComptime(all_contracts, spec.gfx1151_rel);
        const c12 = hsaco.findAsmContractComptime(all_contracts, spec.gfx1201_rel);
        for ([_]hsaco.AsmKernelContract{ c11, c12 }) |c| {
            if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("asm_contracts.tsv entry mismatch");
            if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("asm_contracts.tsv kernarg_bytes mismatch");
            if (!c.fp_mode.isPreciseCompatible()) @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
    for (DECODE_MOE_SPECS) |spec| {
        if (spec.kernarg_kind.byteSize() != spec.kernarg_bytes) @compileError("decode moe kernarg_kind size mismatch");
        if (spec.oracle.len == 0) @compileError("decode moe spec missing oracle");
        const c11 = hsaco.findAsmContractComptime(all_contracts, spec.gfx1151_rel);
        const c12 = hsaco.findAsmContractComptime(all_contracts, spec.gfx1201_rel);
        for ([_]hsaco.AsmKernelContract{ c11, c12 }) |c| {
            if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("decode moe asm_contracts.tsv entry mismatch");
            if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("decode moe asm_contracts.tsv kernarg_bytes mismatch");
            if (c.lds_bytes != spec.lds_bytes) @compileError("decode moe asm_contracts.tsv lds_bytes mismatch");
            if (!c.fp_mode.isPreciseCompatible()) @compileError("decode moe asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
    for (PREFILL_MOE_H16_SPECS) |spec| {
        const c = hsaco.findAsmContractComptime(all_contracts, spec.rel_path);
        if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("h16 moe asm_contracts.tsv entry mismatch");
        if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("h16 moe asm_contracts.tsv kernarg_bytes mismatch");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("h16 moe asm_contracts.tsv fp_mode is not precise-compatible");
    }
    for (PREFILL_MOE_ROUTE_SPECS) |spec| {
        const c = hsaco.findAsmContractComptime(all_contracts, spec.rel_path);
        if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("route moe asm_contracts.tsv entry mismatch");
        if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("route moe asm_contracts.tsv kernarg_bytes mismatch");
        if (c.lds_bytes != spec.lds_bytes) @compileError("route moe asm_contracts.tsv lds_bytes mismatch");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("route moe asm_contracts.tsv fp_mode is not precise-compatible");
    }
    for (HINT_W256_MOE_SPECS) |spec| {
        const c = hsaco.findAsmContractComptime(all_contracts, spec.rel_path);
        if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("hint w256 moe asm_contracts.tsv entry mismatch");
        if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("hint w256 moe asm_contracts.tsv kernarg_bytes mismatch");
        if (c.lds_bytes != spec.lds_bytes) @compileError("hint w256 moe asm_contracts.tsv lds_bytes mismatch");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("hint w256 moe asm_contracts.tsv fp_mode is not precise-compatible");
    }
}

/// Self-inverse 4-column permutation (`c0 c2 c1 c3`) for FP16 WMMA `moe_hgu` / `moe_hdn` `H` rows.
pub inline fn sigmaCol(col: usize) usize {
    const perm = [4]usize{ 0, 2, 1, 3 };
    return (col & ~@as(usize, 3)) + perm[col & 3];
}

/// CPU reference for `pf_gemm_moe_hgu_{iq4xs,q4k,q5k}_c2048`: grouped MoE gate+up+SwiGLU -> FP16 sigma `H`.
pub fn pfMoeHguF16SigmaRef(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_gate_exps: []const u8,
    w_up_exps: []const u8,
    einfo: []const u32,
    slot_tok: []const u32,
    h_f16_sigma_out: []u16,
    c: usize,
    k: usize,
    n: usize,
    n_experts: usize,
    w_fmt: qf.QuantFormat,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_MOE_CHUNK) return MoeRefError.InvalidChunkSize;
    if ((k % w_fmt.blockSize()) != 0 or (k % 32) != 0 or (n % 4) != 0 or n_experts > NUM_EXPERTS) {
        return MoeRefError.InvalidShape;
    }
    const total_slots = c * TOP_K_EXPERTS;
    const x_row_b = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_row_b = (k / w_fmt.blockSize()) * w_fmt.blockBytes();
    const w_exp_b = n * w_row_b;
    if (x_q8_1.len < c * x_row_b or w_gate_exps.len < n_experts * w_exp_b or
        w_up_exps.len < n_experts * w_exp_b or einfo.len < n_experts * 2 or
        slot_tok.len < total_slots or h_f16_sigma_out.len < total_slots * n)
    {
        return MoeRefError.BufferTooSmall;
    }
    const x_deq = try allocator.alloc(f32, c * k);
    defer allocator.free(x_deq);
    for (0..c) |m| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[m * x_row_b ..][0..x_row_b], x_deq[m * k ..][0..k]) catch return MoeRefError.BufferTooSmall;
    }
    const wg_deq = try allocator.alloc(f32, n * k);
    defer allocator.free(wg_deq);
    const wu_deq = try allocator.alloc(f32, n * k);
    defer allocator.free(wu_deq);
    for (0..n_experts) |e| {
        const off = einfo[2 * e + 0];
        const cnt = einfo[2 * e + 1];
        if (cnt == 0) continue;
        for (0..n) |ni| {
            qf.dequantizeRow(w_fmt, w_gate_exps[e * w_exp_b + ni * w_row_b ..][0..w_row_b], wg_deq[ni * k ..][0..k]) catch return MoeRefError.BufferTooSmall;
            qf.dequantizeRow(w_fmt, w_up_exps[e * w_exp_b + ni * w_row_b ..][0..w_row_b], wu_deq[ni * k ..][0..k]) catch return MoeRefError.BufferTooSmall;
        }
        for (0..cnt) |si| {
            const slot: usize = @intCast(off + @as(u32, @intCast(si)));
            const tok: usize = @intCast(slot_tok[slot]);
            const xr = x_deq[tok * k ..][0..k];
            for (0..n) |ni| {
                var g: f64 = 0.0;
                var u: f64 = 0.0;
                const wgr = wg_deq[ni * k ..][0..k];
                const wur = wu_deq[ni * k ..][0..k];
                for (0..k) |ki| {
                    g += @as(f64, xr[ki]) * @as(f64, wgr[ki]);
                    u += @as(f64, xr[ki]) * @as(f64, wur[ki]);
                }
                const hv: f32 = std.math.clamp(@as(f32, @floatCast((g / (1.0 + @exp(-g))) * u)), -65504.0, 65504.0);
                h_f16_sigma_out[slot * n + sigmaCol(ni)] = @bitCast(@as(f16, @floatCast(hv)));
            }
        }
    }
}

/// CPU reference for `pf_gemm_moe_hdn_{q5k,q6k}{,_y16}_c2048`: consumes FP16 sigma `H` and writes
/// `slot_w[slot] * (H[slot] . Wdown[e])` as F32 (`ypair_f32`) and/or saturated F16 (`ypair_f16`).
pub fn pfMoeHdnF16Ref(
    allocator: std.mem.Allocator,
    h_f16_sigma: []const u16,
    w_down_exps: []const u8,
    einfo: []const u32,
    slot_w: []const f32,
    ypair_f32: ?[]f32,
    ypair_f16: ?[]u16,
    c: usize,
    k: usize,
    n: usize,
    n_experts: usize,
    w_fmt: qf.QuantFormat,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_MOE_CHUNK) return MoeRefError.InvalidChunkSize;
    if ((k % w_fmt.blockSize()) != 0 or (k % 4) != 0 or n_experts > NUM_EXPERTS) return MoeRefError.InvalidShape;
    const total_slots = c * TOP_K_EXPERTS;
    const w_row_b = (k / w_fmt.blockSize()) * w_fmt.blockBytes();
    const w_exp_b = n * w_row_b;
    if (h_f16_sigma.len < total_slots * k or w_down_exps.len < n_experts * w_exp_b or
        einfo.len < n_experts * 2 or slot_w.len < total_slots) return MoeRefError.BufferTooSmall;
    if (ypair_f32) |yf| if (yf.len < total_slots * n) return MoeRefError.BufferTooSmall;
    if (ypair_f16) |yh| if (yh.len < total_slots * n) return MoeRefError.BufferTooSmall;
    const wd_deq = try allocator.alloc(f32, n * k);
    defer allocator.free(wd_deq);
    for (0..n_experts) |e| {
        const off = einfo[2 * e + 0];
        const cnt = einfo[2 * e + 1];
        if (cnt == 0) continue;
        for (0..n) |ni| {
            qf.dequantizeRow(w_fmt, w_down_exps[e * w_exp_b + ni * w_row_b ..][0..w_row_b], wd_deq[ni * k ..][0..k]) catch return MoeRefError.BufferTooSmall;
        }
        for (0..cnt) |si| {
            const slot: usize = @intCast(off + @as(u32, @intCast(si)));
            const rw: f64 = @floatCast(slot_w[slot]);
            for (0..n) |ni| {
                var acc: f64 = 0.0;
                const wr = wd_deq[ni * k ..][0..k];
                for (0..k) |ki| {
                    const hv: f32 = @floatCast(@as(f16, @bitCast(h_f16_sigma[slot * k + sigmaCol(ki)])));
                    acc += @as(f64, hv) * @as(f64, wr[ki]);
                }
                const val: f32 = @floatCast(acc * rw);
                if (ypair_f32) |yf| yf[slot * n + ni] = val;
                if (ypair_f16) |yh| yh[slot * n + ni] = @bitCast(@as(f16, @floatCast(std.math.clamp(val, -65504.0, 65504.0))));
            }
        }
    }
}

/// CPU reference for `pf_gemm_moe_combine_h`: reduces FP16 `ypair_f16[tok_slot[t][j]]` into F32 `out[t]`
/// in exact ascending `j = 0..7` order.
pub fn pfMoeCombineHRef(
    out: []f32,
    ypair_f16: []const u16,
    tok_slot: []const u32,
    c: usize,
    n: usize,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_MOE_CHUNK) return MoeRefError.InvalidChunkSize;
    if (out.len < c * n or ypair_f16.len < c * TOP_K_EXPERTS * n or tok_slot.len < c * TOP_K_EXPERTS) {
        return MoeRefError.BufferTooSmall;
    }
    for (0..c) |t| {
        const dst = out[t * n ..][0..n];
        const s0: usize = @intCast(tok_slot[t * TOP_K_EXPERTS + 0]);
        for (0..n) |ni| dst[ni] = @floatCast(@as(f16, @bitCast(ypair_f16[s0 * n + ni])));
        for (1..TOP_K_EXPERTS) |j| {
            const sj: usize = @intCast(tok_slot[t * TOP_K_EXPERTS + j]);
            for (0..n) |ni| dst[ni] += @floatCast(@as(f16, @bitCast(ypair_f16[sj * n + ni])));
        }
    }
}

pub const MoeRefError = error{
    InvalidChunkSize,
    InvalidExpertId,
    DuplicateExpertForToken,
    BufferTooSmall,
    InvalidShape,
    OutOfMemory,
};

/// Shared exact count + exclusive-prefix-sum + ascending-token scatter core used by both
/// `pfMoeGroupPlasm63Ref` (`1 <= C <= 16384`, `einfo[0..512]` only) and `pfMoeGroupRef`
/// (`1 <= C <= 512`, plus `c512` tile worklists).
fn pfMoeGroupCore(
    topk_ids: []const u32,
    topk_w: []const f32,
    c: usize,
    einfo: []u32,
    slot_tok: []u32,
    slot_w: []f32,
    tok_slot: []u32,
    cnt_out: *[NUM_EXPERTS]u32,
    off_out: *[NUM_EXPERTS]u32,
) MoeRefError!void {
    const total_pairs = c * TOP_K_EXPERTS;
    if (topk_ids.len < total_pairs or topk_w.len < total_pairs or
        einfo.len < NUM_EXPERTS * 2 or slot_tok.len < total_pairs or
        slot_w.len < total_pairs or tok_slot.len < total_pairs)
    {
        return MoeRefError.BufferTooSmall;
    }

    cnt_out.* = @splat(0);
    for (0..c) |t| {
        for (0..TOP_K_EXPERTS) |j| {
            const e = topk_ids[t * TOP_K_EXPERTS + j];
            if (e >= NUM_EXPERTS) return MoeRefError.InvalidExpertId;
            for (0..j) |prev| {
                if (topk_ids[t * TOP_K_EXPERTS + prev] == e) return MoeRefError.DuplicateExpertForToken;
            }
            cnt_out[e] += 1;
        }
    }

    var acc: u32 = 0;
    for (0..NUM_EXPERTS) |e| {
        off_out[e] = acc;
        acc += cnt_out[e];
        einfo[2 * e + 0] = off_out[e];
        einfo[2 * e + 1] = cnt_out[e];
    }

    var fill: [NUM_EXPERTS]u32 = @splat(0);
    for (0..c) |t| {
        for (0..TOP_K_EXPERTS) |j| {
            const e = topk_ids[t * TOP_K_EXPERTS + j];
            const s = off_out[e] + fill[e];
            fill[e] += 1;
            slot_tok[s] = @intCast(t);
            slot_w[s] = topk_w[t * TOP_K_EXPERTS + j];
            tok_slot[t * TOP_K_EXPERTS + j] = s;
        }
    }
}

/// Exact CPU reference for `pf_moe_group` (`ROCm/plasm` `63fd4bb`, `1 <= C <= 16384`):
/// writes `einfo[0..512]` (`{ u32 off, u32 cnt }[256]`) and groups `(token, expert)` pairs in exact
/// ascending token order per expert without touching legacy `c512` `tiles_16/tiles_32` worklists.
pub fn pfMoeGroupPlasm63Ref(
    topk_ids: []const u32,
    topk_w: []const f32,
    c: usize,
    einfo: []u32,
    slot_tok: []u32,
    slot_w: []f32,
    tok_slot: []u32,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_MOE_ROUTE_CHUNK) return MoeRefError.InvalidChunkSize;
    var cnt: [NUM_EXPERTS]u32 = undefined;
    var off: [NUM_EXPERTS]u32 = undefined;
    try pfMoeGroupCore(topk_ids, topk_w, c, einfo, slot_tok, slot_w, tok_slot, &cnt, &off);
}

/// Single-owner CPU reference for `pf_moe_topk` (`ROCm/plasm` `63fd4bb`, `1 <= C <= 16384`):
/// row-wise softmax over 256 router logits, iterative top-8 selection using `k_moe_router`'s
/// exact halving-tree argmax (`s = 128, 64, ..., 1`, partner replaces candidate only when
/// strictly greater), and top-8 weight renormalization.
pub fn pfMoeTopkRef(
    logits: []const f32,
    c: usize,
    topk_ids: []u32,
    topk_w: []f32,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_MOE_ROUTE_CHUNK) return MoeRefError.InvalidChunkSize;
    if (logits.len < c * NUM_EXPERTS or topk_ids.len < c * TOP_K_EXPERTS or topk_w.len < c * TOP_K_EXPERTS) {
        return MoeRefError.BufferTooSmall;
    }

    var probs: [NUM_EXPERTS]f64 = undefined;
    var tv: [NUM_EXPERTS]f64 = undefined;
    var ti: [NUM_EXPERTS]u32 = undefined;
    for (0..c) |r| {
        const row = logits[r * NUM_EXPERTS ..][0..NUM_EXPERTS];
        var max_v: f64 = @floatCast(row[0]);
        for (1..NUM_EXPERTS) |e| {
            const v: f64 = @floatCast(row[e]);
            if (v > max_v) max_v = v;
        }
        var sum_e: f64 = 0.0;
        for (0..NUM_EXPERTS) |e| {
            const ev = @exp(@as(f64, @floatCast(row[e])) - max_v);
            probs[e] = ev;
            sum_e += ev;
        }
        for (0..NUM_EXPERTS) |e| probs[e] /= sum_e;

        var w_sum: f64 = 0.0;
        var chosen_w: [TOP_K_EXPERTS]f64 = undefined;
        for (0..TOP_K_EXPERTS) |k| {
            for (0..NUM_EXPERTS) |e| {
                tv[e] = probs[e];
                ti[e] = @intCast(e);
            }
            var s: usize = NUM_EXPERTS / 2;
            while (s >= 1) : (s >>= 1) {
                for (0..s) |l| {
                    if (tv[l + s] > tv[l]) {
                        tv[l] = tv[l + s];
                        ti[l] = ti[l + s];
                    }
                }
            }
            const best_e: usize = @intCast(ti[0]);
            topk_ids[r * TOP_K_EXPERTS + k] = ti[0];
            chosen_w[k] = tv[0];
            w_sum += tv[0];
            probs[best_e] = -1.0;
        }
        for (0..TOP_K_EXPERTS) |k| {
            topk_w[r * TOP_K_EXPERTS + k] = @floatCast(chosen_w[k] / w_sum);
        }
    }
}

/// Single-owner CPU reference for `k_dec_router_dedup` (`ROCm/plasm` `63fd4bb`, `gfx1151`, `1 <= n_tok <= 4`):
/// runs `pfMoeTopkRef` and (when `uniq_ids` is non-null) deduplicates picked experts in exact
/// first-appearance order over `i = tok * 8 + slot`, filling `n_uniq..47` with `(0xFFFFFFFF, 0, 0)`.
pub fn decRouterDedupRef(
    logits: []const f32,
    n_tok: usize,
    topk_ids: []u32,
    topk_w: []f32,
    uniq_ids: ?*[48]u32,
    uniq_mask: ?*[48]u32,
    uniq_slots: ?*[48]u32,
) MoeRefError!usize {
    if (n_tok == 0 or n_tok > 4) return MoeRefError.InvalidChunkSize;
    try pfMoeTopkRef(logits, n_tok, topk_ids, topk_w);
    const uids = uniq_ids orelse return 0;
    const umask = uniq_mask orelse return MoeRefError.BufferTooSmall;
    const uslots = uniq_slots orelse return MoeRefError.BufferTooSmall;
    @memset(uids, DECODE_UNIQ_SENTINEL);
    @memset(umask, 0);
    @memset(uslots, 0);
    var n_uniq: usize = 0;
    for (0..n_tok) |t| {
        for (0..TOP_K_EXPERTS) |j| {
            const e = topk_ids[t * TOP_K_EXPERTS + j];
            var found: ?usize = null;
            for (0..n_uniq) |u| {
                if (uids[u] == e) {
                    found = u;
                    break;
                }
            }
            const u = found orelse blk: {
                const idx = n_uniq;
                uids[idx] = e;
                n_uniq += 1;
                break :blk idx;
            };
            umask[u] |= @as(u32, 1) << @intCast(t);
            uslots[u] |= @as(u32, @intCast(j)) << @intCast(t * 4);
        }
    }
    return n_uniq;
}

/// Exact CPU reference for `pf_gemm_moe_group_c512`:
/// delegates count/prefix/scatter to `pfMoeGroupCore` and appends both dynamic M-tile worklists
/// (`tiles_16` at `+0x1000`, `tiles_32` at `+0x3000`, counts at `+0x0800/+0x0804`).
pub fn pfMoeGroupRef(
    topk_ids: []const u32,
    topk_w: []const f32,
    c: usize,
    einfo: []u32,
    slot_tok: []u32,
    slot_w: []f32,
    tok_slot: []u32,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK) return MoeRefError.InvalidChunkSize;
    if (einfo.len < EINFO_U32_LEN) return MoeRefError.BufferTooSmall;
    var cnt: [NUM_EXPERTS]u32 = undefined;
    var off: [NUM_EXPERTS]u32 = undefined;
    try pfMoeGroupCore(topk_ids, topk_w, c, einfo, slot_tok, slot_w, tok_slot, &cnt, &off);

    // Dynamic M-tile worklists for BM=16 (+0x1000) and BM=32 (+0x3000).
    inline for (.{
        .{ @as(u32, 16), EINFO_NTILES16_U32_OFF, EINFO_TILES16_U32_OFF },
        .{ @as(u32, 32), EINFO_NTILES32_U32_OFF, EINFO_TILES32_U32_OFF },
    }) |cfg| {
        const bm = cfg[0];
        const cnt_off = cfg[1];
        const list_off = cfg[2];
        var t_idx: usize = 0;
        for (0..NUM_EXPERTS) |e| {
            const ec = cnt[e];
            const n_et = (ec + bm - 1) / bm;
            for (0..n_et) |ti| {
                const base = list_off + t_idx * 4;
                einfo[base + 0] = @intCast(e);
                einfo[base + 1] = off[e] + @as(u32, @intCast(ti)) * bm;
                einfo[base + 2] = @min(bm, ec - @as(u32, @intCast(ti)) * bm);
                einfo[base + 3] = 0;
                t_idx += 1;
            }
        }
        einfo[cnt_off] = @intCast(t_idx);
    }
}

/// Single-owner CPU reference for grouped MoE gate+up+SwiGLU -> Q8_1 (`pf_gemm_moe_gu_{iq4xs,q4k,q5k}_c512`).
pub fn pfMoeGuSwigluQ8Ref(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_gate_exps: []const u8,
    w_up_exps: []const u8,
    einfo: []const u32,
    slot_tok: []const u32,
    h_q8_1_out: []u8,
    c: usize,
    k: usize,
    n: usize,
    n_experts: usize,
    w_fmt: qf.QuantFormat,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK) return MoeRefError.InvalidChunkSize;
    if ((k % w_fmt.blockSize()) != 0 or (k % 32) != 0 or (n % 32) != 0 or n_experts > NUM_EXPERTS) {
        return MoeRefError.InvalidShape;
    }
    const total_slots = c * TOP_K_EXPERTS;
    const x_row_b = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_row_b = (k / w_fmt.blockSize()) * w_fmt.blockBytes();
    const w_exp_b = n * w_row_b;
    const h_row_b = (n / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (x_q8_1.len < c * x_row_b or w_gate_exps.len < n_experts * w_exp_b or
        w_up_exps.len < n_experts * w_exp_b or einfo.len < n_experts * 2 or
        slot_tok.len < total_slots or h_q8_1_out.len < total_slots * h_row_b)
    {
        return MoeRefError.BufferTooSmall;
    }

    const x_deq = try allocator.alloc(f32, c * k);
    defer allocator.free(x_deq);
    for (0..c) |m| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[m * x_row_b ..][0..x_row_b], x_deq[m * k ..][0..k]) catch {
            return MoeRefError.BufferTooSmall;
        };
    }

    const wg_deq = try allocator.alloc(f32, n * k);
    defer allocator.free(wg_deq);
    const wu_deq = try allocator.alloc(f32, n * k);
    defer allocator.free(wu_deq);
    const h_row_f32 = try allocator.alloc(f32, n);
    defer allocator.free(h_row_f32);

    for (0..n_experts) |e| {
        const off = einfo[2 * e + 0];
        const cnt = einfo[2 * e + 1];
        if (cnt == 0) continue;
        for (0..n) |ni| {
            qf.dequantizeRow(w_fmt, w_gate_exps[e * w_exp_b + ni * w_row_b ..][0..w_row_b], wg_deq[ni * k ..][0..k]) catch {
                return MoeRefError.BufferTooSmall;
            };
            qf.dequantizeRow(w_fmt, w_up_exps[e * w_exp_b + ni * w_row_b ..][0..w_row_b], wu_deq[ni * k ..][0..k]) catch {
                return MoeRefError.BufferTooSmall;
            };
        }
        for (0..cnt) |si| {
            const slot: usize = @intCast(off + @as(u32, @intCast(si)));
            const tok: usize = @intCast(slot_tok[slot]);
            const xr = x_deq[tok * k ..][0..k];
            for (0..n) |ni| {
                var g: f64 = 0.0;
                var u: f64 = 0.0;
                const wgr = wg_deq[ni * k ..][0..k];
                const wur = wu_deq[ni * k ..][0..k];
                for (0..k) |ki| {
                    g += @as(f64, xr[ki]) * @as(f64, wgr[ki]);
                    u += @as(f64, xr[ki]) * @as(f64, wur[ki]);
                }
                h_row_f32[ni] = @floatCast((g / (1.0 + @exp(-g))) * u);
            }
            _ = qf.quantizeRow(.q8_1_f32, h_row_f32, h_q8_1_out[slot * h_row_b ..][0..h_row_b]) catch {
                return MoeRefError.BufferTooSmall;
            };
        }
    }
}

/// Single-owner CPU reference for grouped MoE down projection scaled by routing weight
/// (`pf_gemm_moe_dn_{q5k,q6k}_c512`): `Ypair[slot][ni] = slot_w[slot] * (H[slot] . Wdown[e][ni])`.
pub fn pfMoeDnWeightedRef(
    allocator: std.mem.Allocator,
    h_q8_1: []const u8,
    w_down_exps: []const u8,
    einfo: []const u32,
    slot_w: []const f32,
    ypair_out: []f32,
    c: usize,
    k: usize,
    n: usize,
    n_experts: usize,
    w_fmt: qf.QuantFormat,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK) return MoeRefError.InvalidChunkSize;
    if ((k % w_fmt.blockSize()) != 0 or (k % 32) != 0 or n_experts > NUM_EXPERTS) {
        return MoeRefError.InvalidShape;
    }
    const total_slots = c * TOP_K_EXPERTS;
    const h_row_b = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_row_b = (k / w_fmt.blockSize()) * w_fmt.blockBytes();
    const w_exp_b = n * w_row_b;
    if (h_q8_1.len < total_slots * h_row_b or w_down_exps.len < n_experts * w_exp_b or
        einfo.len < n_experts * 2 or slot_w.len < total_slots or ypair_out.len < total_slots * n)
    {
        return MoeRefError.BufferTooSmall;
    }

    const h_deq = try allocator.alloc(f32, k);
    defer allocator.free(h_deq);
    const wd_deq = try allocator.alloc(f32, n * k);
    defer allocator.free(wd_deq);

    for (0..n_experts) |e| {
        const off = einfo[2 * e + 0];
        const cnt = einfo[2 * e + 1];
        if (cnt == 0) continue;
        for (0..n) |ni| {
            qf.dequantizeRow(w_fmt, w_down_exps[e * w_exp_b + ni * w_row_b ..][0..w_row_b], wd_deq[ni * k ..][0..k]) catch {
                return MoeRefError.BufferTooSmall;
            };
        }
        for (0..cnt) |si| {
            const slot: usize = @intCast(off + @as(u32, @intCast(si)));
            qf.dequantizeRow(.q8_1_f32, h_q8_1[slot * h_row_b ..][0..h_row_b], h_deq) catch {
                return MoeRefError.BufferTooSmall;
            };
            const rw: f64 = @floatCast(slot_w[slot]);
            for (0..n) |ni| {
                var acc: f64 = 0.0;
                const wr = wd_deq[ni * k ..][0..k];
                for (0..k) |ki| acc += @as(f64, h_deq[ki]) * @as(f64, wr[ki]);
                ypair_out[slot * n + ni] = @floatCast(acc * rw);
            }
        }
    }
}

/// Single-owner exact CPU reference for `pf_gemm_moe_combine`:
/// sums `Ypair[tok_slot[t][j]][ni]` in exact ascending `j = 0..7` order (no atomics).
pub fn pfMoeCombineRef(
    out: []f32,
    ypair: []const f32,
    tok_slot: []const u32,
    c: usize,
    n: usize,
) MoeRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK) return MoeRefError.InvalidChunkSize;
    if (out.len < c * n or ypair.len < c * TOP_K_EXPERTS * n or tok_slot.len < c * TOP_K_EXPERTS) {
        return MoeRefError.BufferTooSmall;
    }
    for (0..c) |t| {
        const dst = out[t * n ..][0..n];
        const s0: usize = @intCast(tok_slot[t * TOP_K_EXPERTS + 0]);
        @memcpy(dst, ypair[s0 * n ..][0..n]);
        for (1..TOP_K_EXPERTS) |j| {
            const sj: usize = @intCast(tok_slot[t * TOP_K_EXPERTS + j]);
            const src = ypair[sj * n ..][0..n];
            for (0..n) |ni| dst[ni] += src[ni];
        }
    }
}

// ── Tests: Manifest, Provenance (all 30 .s blobs + mutants), Group + End-to-End MoE Oracle ──

test "quickgroup-rdna-moe: manifests, 41 contracts (30 dual-chip + 6 plasm63 h16 + 5 route/dec), and provenance + tampered mutants" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 7), PREFILL_MOE_SPECS.len);
    try std.testing.expectEqual(@as(usize, 8), DECODE_MOE_SPECS.len);
    try std.testing.expectEqual(@as(usize, 6), PREFILL_MOE_H16_SPECS.len);
    try std.testing.expectEqual(@as(usize, 5), PREFILL_MOE_ROUTE_SPECS.len);
    try std.testing.expectEqual(@as(usize, 18), HINT_W256_MOE_SPECS.len);

    var blobs: [(PREFILL_MOE_SPECS.len + DECODE_MOE_SPECS.len) * 2 + PREFILL_MOE_H16_SPECS.len + PREFILL_MOE_ROUTE_SPECS.len + HINT_W256_MOE_SPECS.len]hsaco.ProvenanceBlob = undefined;
    var idx: usize = 0;
    for (PREFILL_MOE_SPECS) |spec| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.gfx1151_rel),
        );
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.gfx1201_rel),
        );
        blobs[idx] = .{ .local_path = spec.gfx1151_rel, .bytes = spec.gfx1151_asm };
        idx += 1;
        blobs[idx] = .{ .local_path = spec.gfx1201_rel, .bytes = spec.gfx1201_asm };
        idx += 1;
    }
    for (DECODE_MOE_SPECS) |spec| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.gfx1151_rel),
        );
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.gfx1201_rel),
        );
        blobs[idx] = .{ .local_path = spec.gfx1151_rel, .bytes = spec.gfx1151_asm };
        idx += 1;
        blobs[idx] = .{ .local_path = spec.gfx1201_rel, .bytes = spec.gfx1201_asm };
        idx += 1;
    }
    for (PREFILL_MOE_H16_SPECS) |spec| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.rel_path),
        );
        blobs[idx] = .{ .local_path = spec.rel_path, .bytes = spec.asm_src };
        idx += 1;
    }
    for (PREFILL_MOE_ROUTE_SPECS) |spec| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.rel_path),
        );
        blobs[idx] = .{ .local_path = spec.rel_path, .bytes = spec.asm_src };
        idx += 1;
    }
    for (HINT_W256_MOE_SPECS) |spec| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.rel_path),
        );
        blobs[idx] = .{ .local_path = spec.rel_path, .bytes = spec.asm_src };
        idx += 1;
    }

    const pins = [_]hsaco.ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_PR104 },
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_63FD4BB },
        .{ .source_repo = "quicksilver-ai/quicksilver", .commit_sha = PIN_QUICKSILVER_HINT_W256 },
    };
    try hsaco.verifyProvenanceTsv(&blobs, &pins, PROVENANCE_MANIFEST);

    for ([_]usize{ 0, blobs.len - 1 }) |bi| {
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

test "quickgroup-rdna-moe: plasm63 FP16 sigma HGU -> HDN (F32 & Y16) -> combine_h CPU reference" {
    const a = std.testing.allocator;
    const c: usize = 6;
    const n_exp: usize = 16;
    const k_in: usize = 256;
    const ffn_n: usize = 256;
    const n_out: usize = 32;
    var prng = std.Random.DefaultPrng.init(0x5153_4d4f_4548_3136);
    const rng = prng.random();

    const topk_ids = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(topk_ids);
    const topk_w = try a.alloc(f32, c * TOP_K_EXPERTS);
    defer a.free(topk_w);
    for (0..c) |t| {
        var ws: f32 = 0.0;
        for (0..TOP_K_EXPERTS) |j| {
            topk_ids[t * TOP_K_EXPERTS + j] = @intCast((t * 3 + j) % n_exp);
            const w = 0.1 + rng.float(f32);
            topk_w[t * TOP_K_EXPERTS + j] = w;
            ws += w;
        }
        for (0..TOP_K_EXPERTS) |j| topk_w[t * TOP_K_EXPERTS + j] /= ws;
    }
    const einfo = try a.alloc(u32, EINFO_U32_LEN);
    defer a.free(einfo);
    @memset(einfo, 0);
    const slot_tok = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(slot_tok);
    const slot_w = try a.alloc(f32, c * TOP_K_EXPERTS);
    defer a.free(slot_w);
    const tok_slot = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(tok_slot);
    try pfMoeGroupRef(topk_ids, topk_w, c, einfo, slot_tok, slot_w, tok_slot);

    const x_q8 = try a.alloc(u8, c * (k_in / 32) * 40);
    defer a.free(x_q8);
    var tmp: [256]f32 = undefined;
    for (0..c) |t| {
        for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
        _ = try qf.quantizeRow(.q8_1_f32, &tmp, x_q8[t * (k_in / 32) * 40 ..][0 .. (k_in / 32) * 40]);
    }
    const wg_rb = (k_in / 256) * qf.QuantFormat.gguf_q4_k.blockBytes();
    const wd_rb = (ffn_n / 256) * qf.QuantFormat.gguf_q5_k.blockBytes();
    const wg = try a.alloc(u8, n_exp * ffn_n * wg_rb);
    defer a.free(wg);
    const wu = try a.alloc(u8, n_exp * ffn_n * wg_rb);
    defer a.free(wu);
    const wd = try a.alloc(u8, n_exp * n_out * wd_rb);
    defer a.free(wd);
    for (0..n_exp * ffn_n) |r| {
        for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
        _ = try qf.quantizeRow(.gguf_q4_k, &tmp, wg[r * wg_rb ..][0..wg_rb]);
        for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
        _ = try qf.quantizeRow(.gguf_q4_k, &tmp, wu[r * wg_rb ..][0..wg_rb]);
    }
    for (0..n_exp * n_out) |r| {
        for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
        _ = try qf.quantizeRow(.gguf_q5_k, &tmp, wd[r * wd_rb ..][0..wd_rb]);
    }
    const h_sig = try a.alloc(u16, c * TOP_K_EXPERTS * ffn_n);
    defer a.free(h_sig);
    const yp_f32 = try a.alloc(f32, c * TOP_K_EXPERTS * n_out);
    defer a.free(yp_f32);
    const yp_f16 = try a.alloc(u16, c * TOP_K_EXPERTS * n_out);
    defer a.free(yp_f16);
    const out_f32 = try a.alloc(f32, c * n_out);
    defer a.free(out_f32);
    const out_h16 = try a.alloc(f32, c * n_out);
    defer a.free(out_h16);
    try pfMoeHguF16SigmaRef(a, x_q8, wg, wu, einfo, slot_tok, h_sig, c, k_in, ffn_n, n_exp, .gguf_q4_k);
    try pfMoeHdnF16Ref(a, h_sig, wd, einfo, slot_w, yp_f32, yp_f16, c, ffn_n, n_out, n_exp, .gguf_q5_k);
    try pfMoeCombineRef(out_f32, yp_f32, tok_slot, c, n_out);
    try pfMoeCombineHRef(out_h16, yp_f16, tok_slot, c, n_out);
    for (out_f32, out_h16) |f, h| try std.testing.expect(@abs(f - h) < 0.02);
}

test "quickgroup-rdna-moe: group worklists (BM=16/32) + end-to-end IQ4_XS/Q4_K/Q5_K/Q6_K MoE pipeline" {
    const a = std.testing.allocator;
    const c: usize = 35; // forces one expert to span >32 tokens (multi-tile for both BM=16 and BM=32!)
    const n_exp: usize = 16;
    const k_in: usize = 256;
    const ffn_n: usize = 256;
    const n_out: usize = 64;

    var prng = std.Random.DefaultPrng.init(0x5153_4d4f_455f_5046);
    const rng = prng.random();

    const topk_ids = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(topk_ids);
    const topk_w = try a.alloc(f32, c * TOP_K_EXPERTS);
    defer a.free(topk_w);

    for (0..c) |t| {
        // Every token routes to expert 0 (cnt[0] == 35 -> 3 tiles of BM=16, 2 tiles of BM=32)
        // plus 7 distinct experts in 1..n_exp-1, with distinct per-(t, j) routing weights so any
        // slot_w / slot_tok / tok_slot permutation is caught immediately.
        topk_ids[t * TOP_K_EXPERTS + 0] = 0;
        topk_w[t * TOP_K_EXPERTS + 0] = 0.15 + 0.002 * @as(f32, @floatFromInt(t));
        for (1..TOP_K_EXPERTS) |j| {
            topk_ids[t * TOP_K_EXPERTS + j] = @intCast(((t + j) % (n_exp - 1)) + 1);
            topk_w[t * TOP_K_EXPERTS + j] = 0.06 + 0.017 * @as(f32, @floatFromInt(j)) + 0.001 * @as(f32, @floatFromInt(t));
        }
    }

    const einfo = try a.alloc(u32, EINFO_U32_LEN);
    defer a.free(einfo);
    @memset(einfo, 0);
    const slot_tok = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(slot_tok);
    const slot_w = try a.alloc(f32, c * TOP_K_EXPERTS);
    defer a.free(slot_w);
    const tok_slot = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(tok_slot);

    try pfMoeGroupRef(topk_ids, topk_w, c, einfo, slot_tok, slot_w, tok_slot);

    // Check exact expert-0 grouping and BM=16/BM=32 worklists.
    try std.testing.expectEqual(@as(u32, 0), einfo[0]);
    try std.testing.expectEqual(@as(u32, 35), einfo[1]);
    for (0..35) |i| try std.testing.expectEqual(@as(u32, @intCast(i)), slot_tok[i]);
    // Expert 0's BM=16 tiles: {0, 0, 16, 0}, {0, 16, 16, 0}, {0, 32, 3, 0}
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 16, 0 }, einfo[EINFO_TILES16_U32_OFF..][0..4]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 16, 16, 0 }, einfo[EINFO_TILES16_U32_OFF + 4 ..][0..4]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 32, 3, 0 }, einfo[EINFO_TILES16_U32_OFF + 8 ..][0..4]);
    // Expert 0's BM=32 tiles: {0, 0, 32, 0}, {0, 32, 3, 0}
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 32, 0 }, einfo[EINFO_TILES32_U32_OFF..][0..4]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 32, 3, 0 }, einfo[EINFO_TILES32_U32_OFF + 4 ..][0..4]);
    // Verify exact total tile counts = sum_e ceil(cnt[e] / BM) across all 256 experts.
    var exp_ntiles16: u32 = 0;
    var exp_ntiles32: u32 = 0;
    for (0..NUM_EXPERTS) |e| {
        const cnt_e = einfo[2 * e + 1];
        exp_ntiles16 += (cnt_e + 15) / 16;
        exp_ntiles32 += (cnt_e + 31) / 32;
    }
    try std.testing.expectEqual(exp_ntiles16, einfo[EINFO_NTILES16_U32_OFF]);
    try std.testing.expectEqual(exp_ntiles32, einfo[EINFO_NTILES32_U32_OFF]);

    // Run full GU -> DN -> Combine pipeline with IQ4_XS + Q5_K and Q4_K + Q6_K.
    const x_q8 = try a.alloc(u8, c * (k_in / 32) * 40);
    defer a.free(x_q8);
    const tmp_k = try a.alloc(f32, k_in);
    defer a.free(tmp_k);
    for (0..c) |t| {
        for (tmp_k) |*v| v.* = (rng.float(f32) - 0.5) * 1.2;
        _ = try qf.quantizeRow(.q8_1_f32, tmp_k, x_q8[t * (k_in / 32) * 40 ..][0 .. (k_in / 32) * 40]);
    }

    for ([_]struct { gu: qf.QuantFormat, dn: qf.QuantFormat }{
        .{ .gu = .gguf_iq4_xs, .dn = .gguf_q5_k },
        .{ .gu = .gguf_q4_k, .dn = .gguf_q6_k },
    }) |pair| {
        const wg_row_b = (k_in / pair.gu.blockSize()) * pair.gu.blockBytes();
        const wd_row_b = (ffn_n / pair.dn.blockSize()) * pair.dn.blockBytes();
        const wg = try a.alloc(u8, n_exp * ffn_n * wg_row_b);
        defer a.free(wg);
        const wu = try a.alloc(u8, n_exp * ffn_n * wg_row_b);
        defer a.free(wu);
        const wd = try a.alloc(u8, n_exp * n_out * wd_row_b);
        defer a.free(wd);
        for (0..n_exp * ffn_n) |r| {
            for (tmp_k) |*v| v.* = (rng.float(f32) - 0.5) * 0.25;
            _ = try qf.quantizeRow(pair.gu, tmp_k, wg[r * wg_row_b ..][0..wg_row_b]);
            for (tmp_k) |*v| v.* = (rng.float(f32) - 0.5) * 0.25;
            _ = try qf.quantizeRow(pair.gu, tmp_k, wu[r * wg_row_b ..][0..wg_row_b]);
        }
        for (0..n_exp * n_out) |r| {
            for (tmp_k) |*v| v.* = (rng.float(f32) - 0.5) * 0.25;
            _ = try qf.quantizeRow(pair.dn, tmp_k, wd[r * wd_row_b ..][0..wd_row_b]);
        }

        const h_q8 = try a.alloc(u8, c * TOP_K_EXPERTS * (ffn_n / 32) * 40);
        defer a.free(h_q8);
        const ypair = try a.alloc(f32, c * TOP_K_EXPERTS * n_out);
        defer a.free(ypair);
        const out = try a.alloc(f32, c * n_out);
        defer a.free(out);

        try pfMoeGuSwigluQ8Ref(a, x_q8, wg, wu, einfo, slot_tok, h_q8, c, k_in, ffn_n, n_exp, pair.gu);
        try pfMoeDnWeightedRef(a, h_q8, wd, einfo, slot_w, ypair, c, ffn_n, n_out, n_exp, pair.dn);
        try pfMoeCombineRef(out, ypair, tok_slot, c, n_out);

        // Direct ungrouped oracle (zero einfo / slot_tok / slot_w / tok_slot):
        //   out_direct[t] = sum_{j=0..7} topk_w[t, j] * down_e(q8_1(silu(gate_e x_t) * up_e x_t))
        // Must match the grouped pipeline BIT-FOR-BIT across every token and channel.
        const out_direct = try a.alloc(f32, c * n_out);
        defer a.free(out_direct);
        const x_deq = try a.alloc(f32, k_in);
        defer a.free(x_deq);
        const w_k = try a.alloc(f32, k_in);
        defer a.free(w_k);
        const w_u = try a.alloc(f32, k_in);
        defer a.free(w_u);
        const h_f32 = try a.alloc(f32, ffn_n);
        defer a.free(h_f32);
        const h_q8_one = try a.alloc(u8, (ffn_n / 32) * 40);
        defer a.free(h_q8_one);
        const h_deq = try a.alloc(f32, ffn_n);
        defer a.free(h_deq);
        const wd_row = try a.alloc(f32, ffn_n);
        defer a.free(wd_row);

        for (0..c) |t| {
            try qf.dequantizeRow(.q8_1_f32, x_q8[t * (k_in / 32) * 40 ..][0 .. (k_in / 32) * 40], x_deq);
            var tok_acc: [64]f32 = @splat(0.0);
            for (0..TOP_K_EXPERTS) |j| {
                const e: usize = @intCast(topk_ids[t * TOP_K_EXPERTS + j]);
                const rw: f64 = @floatCast(topk_w[t * TOP_K_EXPERTS + j]);
                for (0..ffn_n) |fi| {
                    const row_idx = e * ffn_n + fi;
                    try qf.dequantizeRow(pair.gu, wg[row_idx * wg_row_b ..][0..wg_row_b], w_k);
                    try qf.dequantizeRow(pair.gu, wu[row_idx * wg_row_b ..][0..wg_row_b], w_u);
                    var g_acc: f64 = 0.0;
                    var u_acc: f64 = 0.0;
                    for (0..k_in) |ki| {
                        g_acc += @as(f64, x_deq[ki]) * @as(f64, w_k[ki]);
                        u_acc += @as(f64, x_deq[ki]) * @as(f64, w_u[ki]);
                    }
                    h_f32[fi] = @floatCast((g_acc / (1.0 + @exp(-g_acc))) * u_acc);
                }
                _ = try qf.quantizeRow(.q8_1_f32, h_f32, h_q8_one);
                try qf.dequantizeRow(.q8_1_f32, h_q8_one, h_deq);
                for (0..n_out) |oi| {
                    const row_idx = e * n_out + oi;
                    try qf.dequantizeRow(pair.dn, wd[row_idx * wd_row_b ..][0..wd_row_b], wd_row);
                    var d_acc: f64 = 0.0;
                    for (0..ffn_n) |fi| d_acc += @as(f64, h_deq[fi]) * @as(f64, wd_row[fi]);
                    const contrib: f32 = @floatCast(d_acc * rw);
                    tok_acc[oi] += contrib;
                }
            }
            @memcpy(out_direct[t * n_out ..][0..n_out], tok_acc[0..n_out]);
        }
        try std.testing.expectEqualSlices(f32, out_direct, out);

        // Mutant check: corrupting slot_w[0] MUST cause grouped output to diverge from out_direct.
        const bad_slot_w = try a.dupe(f32, slot_w);
        defer a.free(bad_slot_w);
        bad_slot_w[0] = slot_w[1] + 0.5;
        const bad_ypair = try a.alloc(f32, c * TOP_K_EXPERTS * n_out);
        defer a.free(bad_ypair);
        const bad_out = try a.alloc(f32, c * n_out);
        defer a.free(bad_out);
        try pfMoeDnWeightedRef(a, h_q8, wd, einfo, bad_slot_w, bad_ypair, c, ffn_n, n_out, n_exp, pair.dn);
        try pfMoeCombineRef(bad_out, bad_ypair, tok_slot, c, n_out);
        try std.testing.expect(!std.mem.eql(f32, out_direct, bad_out));
    }

    // Negative check: duplicate expert for a single token must fail closed.
    topk_ids[1] = topk_ids[0];
    try std.testing.expectError(
        MoeRefError.DuplicateExpertForToken,
        pfMoeGroupRef(topk_ids, topk_w, c, einfo, slot_tok, slot_w, tok_slot),
    );
}

test "quickgroup-rdna-moe: plasm63 pf_moe_topk + pf_moe_group CPU reference (ties, large C=1025, negative checks)" {
    const a = std.testing.allocator;
    const c: usize = 1025; // spans >1 1024-token bitmap block in pf_moe_group
    const logits = try a.alloc(f32, c * NUM_EXPERTS);
    defer a.free(logits);
    var prng = std.Random.DefaultPrng.init(0x5153_524f_5554_4531);
    const rng = prng.random();
    for (logits) |*v| v.* = (rng.float(f32) - 0.5) * 6.0;
    // Plant an exact 4-way tie on row 0 among experts {5, 17, 130, 250}: the halving tree decides tie order.
    for (0..NUM_EXPERTS) |e| logits[e] = -10.0;
    logits[5] = 4.0;
    logits[17] = 4.0;
    logits[130] = 4.0;
    logits[250] = 4.0;
    logits[3] = 2.0;
    logits[99] = 2.0;
    logits[200] = 2.0;
    logits[255] = 2.0;

    const topk_ids = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(topk_ids);
    const topk_w = try a.alloc(f32, c * TOP_K_EXPERTS);
    defer a.free(topk_w);
    try pfMoeTopkRef(logits, c, topk_ids, topk_w);
    // Exact halving-tree tie order for {5, 17, 130, 250} (all 4.0) and {3, 99, 200, 255} (all 2.0):
    // s=128..1 folds indices modulo powers of 2: 130 (l=2->0), 250 (l=26->10->2->0), 17 (l=17->1), 5 (l=5->1),
    // then 200 (l=8->0), 3 (l=3->1, beats 99 at s=32), 99 (l=3->1), 255 (l=31).
    try std.testing.expectEqualSlices(u32, &.{ 130, 250, 17, 5, 200, 3, 99, 255 }, topk_ids[0..8]);
    var wsum: f32 = 0;
    for (topk_w[0..8]) |w| wsum += w;
    try std.testing.expect(@abs(wsum - 1.0) < 1e-6);

    const einfo = try a.alloc(u32, NUM_EXPERTS * 2);
    defer a.free(einfo);
    const slot_tok = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(slot_tok);
    const slot_w = try a.alloc(f32, c * TOP_K_EXPERTS);
    defer a.free(slot_w);
    const tok_slot = try a.alloc(u32, c * TOP_K_EXPERTS);
    defer a.free(tok_slot);
    try pfMoeGroupPlasm63Ref(topk_ids, topk_w, c, einfo, slot_tok, slot_w, tok_slot);

    // Check total slot count and strict ascending token order within every expert.
    var total_cnt: u32 = 0;
    for (0..NUM_EXPERTS) |e| {
        const off = einfo[2 * e];
        const cnt = einfo[2 * e + 1];
        try std.testing.expectEqual(total_cnt, off);
        total_cnt += cnt;
        for (1..cnt) |i| {
            try std.testing.expect(slot_tok[off + i - 1] < slot_tok[off + i]);
        }
    }
    try std.testing.expectEqual(@as(u32, @intCast(c * TOP_K_EXPERTS)), total_cnt);
    for (0..c) |t| {
        for (0..TOP_K_EXPERTS) |j| {
            const s = tok_slot[t * TOP_K_EXPERTS + j];
            try std.testing.expectEqual(@as(u32, @intCast(t)), slot_tok[s]);
            try std.testing.expectEqual(topk_w[t * TOP_K_EXPERTS + j], slot_w[s]);
        }
    }

    // Fail-closed bounds checks.
    try std.testing.expectError(MoeRefError.InvalidChunkSize, pfMoeTopkRef(logits, 0, topk_ids, topk_w));
    try std.testing.expectError(MoeRefError.InvalidChunkSize, pfMoeTopkRef(logits, MAX_PREFILL_MOE_ROUTE_CHUNK + 1, topk_ids, topk_w));
    try std.testing.expectError(MoeRefError.InvalidChunkSize, pfMoeGroupPlasm63Ref(topk_ids, topk_w, 0, einfo, slot_tok, slot_w, tok_slot));
    try std.testing.expectError(MoeRefError.InvalidChunkSize, pfMoeGroupPlasm63Ref(topk_ids, topk_w, MAX_PREFILL_MOE_ROUTE_CHUNK + 1, einfo, slot_tok, slot_w, tok_slot));
}

/// Single-owner CPU reference for all 6 single-read B=8 decode MoE gate+up+SwiGLU kernels:
///   - `k_moe_gu_{iq4xs,q4k,q5k}_b8_sr` (`out_f32` non-null, `out_q8` null)
///   - `k_moe_gu_{iq4xs,q4k,q5k}_b8_sr_q8` (`out_q8` non-null, inline Q8_1 F32)
/// Consumes `(uniq_ids, uniq_mask, uniq_slots)` emitted by the single-owner dedup kernel
/// `qs_fusion_moe_dedup_u32` (`rdna_routing_ref.moeDedup`), where `uniq_slots[u]` packs 4-bit
/// nibbles `slot(t) = (uniq_slots[u] >> (4 * t)) & 7`.
pub fn decodeMoeGuB8SrRef(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_gate_exps: []const u8,
    w_up_exps: []const u8,
    uniq_ids: *const [MAX_DECODE_UNIQUE_EXPERTS]u32,
    uniq_mask: *const [MAX_DECODE_UNIQUE_EXPERTS]u32,
    uniq_slots: *const [MAX_DECODE_UNIQUE_EXPERTS]u32,
    out_f32: ?[]f32,
    out_q8: ?[]u8,
    batch: usize,
    k: usize,
    n: usize,
    n_experts: usize,
    w_fmt: qf.QuantFormat,
) MoeRefError!void {
    if (batch == 0 or batch > 8) return MoeRefError.InvalidChunkSize;
    if ((k % w_fmt.blockSize()) != 0 or (k % 32) != 0 or (n % 32) != 0 or n_experts > NUM_EXPERTS) {
        return MoeRefError.InvalidShape;
    }
    const x_row_b = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_row_b = (k / w_fmt.blockSize()) * w_fmt.blockBytes();
    const w_exp_b = n * w_row_b;
    const h_row_b = (n / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (x_q8_1.len < batch * x_row_b or w_gate_exps.len < n_experts * w_exp_b or w_up_exps.len < n_experts * w_exp_b) {
        return MoeRefError.BufferTooSmall;
    }
    if (out_f32) |of| if (of.len < batch * TOP_K_EXPERTS * n) return MoeRefError.BufferTooSmall;
    if (out_q8) |oq| if (oq.len < batch * TOP_K_EXPERTS * h_row_b) return MoeRefError.BufferTooSmall;

    const x_deq = try allocator.alloc(f32, batch * k);
    defer allocator.free(x_deq);
    for (0..batch) |t| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[t * x_row_b ..][0..x_row_b], x_deq[t * k ..][0..k]) catch {
            return MoeRefError.BufferTooSmall;
        };
    }
    const wg_deq = try allocator.alloc(f32, n * k);
    defer allocator.free(wg_deq);
    const wu_deq = try allocator.alloc(f32, n * k);
    defer allocator.free(wu_deq);
    const h_row = try allocator.alloc(f32, n);
    defer allocator.free(h_row);

    for (0..MAX_DECODE_UNIQUE_EXPERTS) |u| {
        const e_raw = uniq_ids[u];
        if (e_raw == DECODE_UNIQ_SENTINEL) break;
        const e: usize = @intCast(e_raw);
        if (e >= n_experts) return MoeRefError.InvalidExpertId;
        const mask = uniq_mask[u];
        if (mask == 0) continue;

        for (0..n) |ni| {
            qf.dequantizeRow(w_fmt, w_gate_exps[e * w_exp_b + ni * w_row_b ..][0..w_row_b], wg_deq[ni * k ..][0..k]) catch {
                return MoeRefError.BufferTooSmall;
            };
            qf.dequantizeRow(w_fmt, w_up_exps[e * w_exp_b + ni * w_row_b ..][0..w_row_b], wu_deq[ni * k ..][0..k]) catch {
                return MoeRefError.BufferTooSmall;
            };
        }

        for (0..batch) |t| {
            if ((mask & (@as(u32, 1) << @intCast(t))) == 0) continue;
            const slot: usize = @intCast((uniq_slots[u] >> @intCast(t * 4)) & 7);
            const xr = x_deq[t * k ..][0..k];
            for (0..n) |ni| {
                var g: f64 = 0.0;
                var up: f64 = 0.0;
                const wgr = wg_deq[ni * k ..][0..k];
                const wur = wu_deq[ni * k ..][0..k];
                for (0..k) |ki| {
                    g += @as(f64, xr[ki]) * @as(f64, wgr[ki]);
                    up += @as(f64, xr[ki]) * @as(f64, wur[ki]);
                }
                h_row[ni] = @floatCast((g / (1.0 + @exp(-g))) * up);
            }
            if (out_f32) |of| {
                @memcpy(of[(t * TOP_K_EXPERTS + slot) * n ..][0..n], h_row);
            }
            if (out_q8) |oq| {
                const off = (t * TOP_K_EXPERTS + slot) * h_row_b;
                _ = qf.quantizeRow(.q8_1_f32, h_row, oq[off .. off + h_row_b]) catch {
                    return MoeRefError.BufferTooSmall;
                };
            }
        }
    }
}

/// Single-owner CPU reference for both pipelined B=8 decode MoE down kernels
/// (`k_moe_dn_q5k_b8_pipe`, `k_moe_dn_q6k_b8_pipe`): reads each unique expert's down weight ONCE
/// across its active tokens using nibble-packed `uniq_slots[u]`, multiplies by `topk_w[t, slot]`,
/// and accumulates into `out_f32 [B, n_out]`.
pub fn decodeMoeDnB8PipeRef(
    allocator: std.mem.Allocator,
    h_q8_1: []const u8,
    w_down_exps: []const u8,
    topk_w: []const f32,
    uniq_ids: *const [MAX_DECODE_UNIQUE_EXPERTS]u32,
    uniq_mask: *const [MAX_DECODE_UNIQUE_EXPERTS]u32,
    uniq_slots: *const [MAX_DECODE_UNIQUE_EXPERTS]u32,
    out_f32: []f32,
    batch: usize,
    k_ffn: usize,
    n_out: usize,
    n_experts: usize,
    w_fmt: qf.QuantFormat,
) MoeRefError!void {
    if (batch == 0 or batch > 8) return MoeRefError.InvalidChunkSize;
    if ((k_ffn % w_fmt.blockSize()) != 0 or (k_ffn % 32) != 0 or n_out == 0 or n_experts > NUM_EXPERTS) {
        return MoeRefError.InvalidShape;
    }
    const h_row_b = (k_ffn / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_row_b = (k_ffn / w_fmt.blockSize()) * w_fmt.blockBytes();
    const w_exp_b = n_out * w_row_b;
    if (h_q8_1.len < batch * TOP_K_EXPERTS * h_row_b or w_down_exps.len < n_experts * w_exp_b or
        topk_w.len < batch * TOP_K_EXPERTS or out_f32.len < batch * n_out)
    {
        return MoeRefError.BufferTooSmall;
    }

    @memset(out_f32[0 .. batch * n_out], 0.0);
    const h_deq = try allocator.alloc(f32, k_ffn);
    defer allocator.free(h_deq);
    const wd_row = try allocator.alloc(f32, k_ffn);
    defer allocator.free(wd_row);

    for (0..MAX_DECODE_UNIQUE_EXPERTS) |u| {
        const e_raw = uniq_ids[u];
        if (e_raw == DECODE_UNIQ_SENTINEL) break;
        const e: usize = @intCast(e_raw);
        if (e >= n_experts) return MoeRefError.InvalidExpertId;
        const mask = uniq_mask[u];
        if (mask == 0) continue;

        for (0..n_out) |oi| {
            qf.dequantizeRow(w_fmt, w_down_exps[e * w_exp_b + oi * w_row_b ..][0..w_row_b], wd_row) catch {
                return MoeRefError.BufferTooSmall;
            };
            for (0..batch) |t| {
                if ((mask & (@as(u32, 1) << @intCast(t))) == 0) continue;
                const slot: usize = @intCast((uniq_slots[u] >> @intCast(t * 4)) & 7);
                const h_off = (t * TOP_K_EXPERTS + slot) * h_row_b;
                qf.dequantizeRow(.q8_1_f32, h_q8_1[h_off .. h_off + h_row_b], h_deq) catch {
                    return MoeRefError.BufferTooSmall;
                };
                var acc: f64 = 0.0;
                for (0..k_ffn) |ki| acc += @as(f64, h_deq[ki]) * @as(f64, wd_row[ki]);
                const contrib: f32 = @floatCast(acc * @as(f64, topk_w[t * TOP_K_EXPERTS + slot]));
                out_f32[t * n_out + oi] += contrib;
            }
        }
    }
}

test "quickgroup-rdna-moe: decode dedup -> single-read gate+up (FP32 & Q8_1) -> pipelined down matches prefill oracle across IQ4_XS/Q4_K/Q5_K/Q6_K" {
    const a = std.testing.allocator;
    const batch: usize = 4;
    const k_in: usize = 256;
    const ffn_n: usize = 256;
    const n_out: usize = 64;
    const n_exp: usize = 16;

    var prng = std.Random.DefaultPrng.init(0x5153_4445_434d_4f45);
    const rng = prng.random();

    const topk_ids = try a.alloc(u32, batch * TOP_K_EXPERTS);
    defer a.free(topk_ids);
    const topk_w = try a.alloc(f32, batch * TOP_K_EXPERTS);
    defer a.free(topk_w);
    for (0..batch) |t| {
        var ws: f32 = 0.0;
        for (0..TOP_K_EXPERTS) |j| {
            topk_ids[t * TOP_K_EXPERTS + j] = @intCast((t * 3 + j) % n_exp);
            const w = 0.1 + rng.float(f32);
            topk_w[t * TOP_K_EXPERTS + j] = w;
            ws += w;
        }
        for (0..TOP_K_EXPERTS) |j| topk_w[t * TOP_K_EXPERTS + j] /= ws;
    }

    var uniq_ids: [MAX_DECODE_UNIQUE_EXPERTS]u32 = undefined;
    var uniq_mask: [MAX_DECODE_UNIQUE_EXPERTS]u32 = undefined;
    var uniq_slots: [MAX_DECODE_UNIQUE_EXPERTS]u32 = undefined;
    var n_uniq: u32 = 0;
    try rdna_routing.moeDedup(
        topk_ids,
        &uniq_ids,
        &uniq_mask,
        &uniq_slots,
        &n_uniq,
        batch,
        TOP_K_EXPERTS,
        MAX_DECODE_UNIQUE_EXPERTS,
    );
    try std.testing.expect(n_uniq >= TOP_K_EXPERTS and n_uniq <= n_exp);

    const x_f32 = try a.alloc(f32, batch * k_in);
    defer a.free(x_f32);
    for (x_f32) |*v| v.* = (rng.float(f32) - 0.5) * 1.2;
    const x_q8 = try a.alloc(u8, batch * (k_in / 32) * 40);
    defer a.free(x_q8);
    for (0..batch) |t| _ = try qf.quantizeRow(.q8_1_f32, x_f32[t * k_in ..][0..k_in], x_q8[t * (k_in / 32) * 40 ..][0 .. (k_in / 32) * 40]);

    const einfo = try a.alloc(u32, EINFO_U32_LEN);
    defer a.free(einfo);
    const slot_tok = try a.alloc(u32, batch * TOP_K_EXPERTS);
    defer a.free(slot_tok);
    const slot_w = try a.alloc(f32, batch * TOP_K_EXPERTS);
    defer a.free(slot_w);
    const tok_slot = try a.alloc(u32, batch * TOP_K_EXPERTS);
    defer a.free(tok_slot);
    try pfMoeGroupRef(topk_ids, topk_w, batch, einfo, slot_tok, slot_w, tok_slot);

    for ([_]struct { gu: qf.QuantFormat, dn: qf.QuantFormat }{
        .{ .gu = .gguf_iq4_xs, .dn = .gguf_q5_k },
        .{ .gu = .gguf_q4_k, .dn = .gguf_q6_k },
        .{ .gu = .gguf_q5_k, .dn = .gguf_q5_k },
    }) |pair| {
        const wg_rb = (k_in / pair.gu.blockSize()) * pair.gu.blockBytes();
        const wd_rb = (ffn_n / pair.dn.blockSize()) * pair.dn.blockBytes();
        const wg = try a.alloc(u8, n_exp * ffn_n * wg_rb);
        defer a.free(wg);
        const wu = try a.alloc(u8, n_exp * ffn_n * wg_rb);
        defer a.free(wu);
        const wd = try a.alloc(u8, n_exp * n_out * wd_rb);
        defer a.free(wd);
        var tmp: [256]f32 = undefined;
        for (0..n_exp * ffn_n) |r| {
            for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.25;
            _ = try qf.quantizeRow(pair.gu, &tmp, wg[r * wg_rb ..][0..wg_rb]);
            for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.25;
            _ = try qf.quantizeRow(pair.gu, &tmp, wu[r * wg_rb ..][0..wg_rb]);
        }
        for (0..n_exp * n_out) |r| {
            for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.25;
            _ = try qf.quantizeRow(pair.dn, &tmp, wd[r * wd_rb ..][0..wd_rb]);
        }

        const dec_h_f32 = try a.alloc(f32, batch * TOP_K_EXPERTS * ffn_n);
        defer a.free(dec_h_f32);
        const dec_h_q8 = try a.alloc(u8, batch * TOP_K_EXPERTS * (ffn_n / 32) * 40);
        defer a.free(dec_h_q8);
        const dec_out = try a.alloc(f32, batch * n_out);
        defer a.free(dec_out);

        try decodeMoeGuB8SrRef(a, x_q8, wg, wu, &uniq_ids, &uniq_mask, &uniq_slots, dec_h_f32, dec_h_q8, batch, k_in, ffn_n, n_exp, pair.gu);
        try decodeMoeDnB8PipeRef(a, dec_h_q8, wd, topk_w, &uniq_ids, &uniq_mask, &uniq_slots, dec_out, batch, ffn_n, n_out, n_exp, pair.dn);

        // Compare against prefill grouped pipeline (must agree within 1e-5 — order of expert sum differs by <=1 ULP).
        const pf_h_q8 = try a.alloc(u8, batch * TOP_K_EXPERTS * (ffn_n / 32) * 40);
        defer a.free(pf_h_q8);
        const pf_ypair = try a.alloc(f32, batch * TOP_K_EXPERTS * n_out);
        defer a.free(pf_ypair);
        const pf_out = try a.alloc(f32, batch * n_out);
        defer a.free(pf_out);
        try pfMoeGuSwigluQ8Ref(a, x_q8, wg, wu, einfo, slot_tok, pf_h_q8, batch, k_in, ffn_n, n_exp, pair.gu);
        try pfMoeDnWeightedRef(a, pf_h_q8, wd, einfo, slot_w, pf_ypair, batch, ffn_n, n_out, n_exp, pair.dn);
        try pfMoeCombineRef(pf_out, pf_ypair, tok_slot, batch, n_out);

        for (pf_out, dec_out) |p, d| try std.testing.expect(@abs(p - d) < 1e-5);
    }
}
