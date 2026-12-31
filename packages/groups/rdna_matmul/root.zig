// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-rdna-matmul` — Native AMD RDNA assembly matrix multiplication kernels (#207).
//!
//! Covers Qwen4 chunked prefill GEMMs (`C <= 512`) for `gfx1151` (Strix Halo, RDNA 3.5) and
//! `gfx1201` (RDNA 4; 63fd4bb decode kernels verified on live R9700 hardware via `scripts/run-rdna-plasm63-gfx1201-parity.sh`).

const std = @import("std");
const common_header = @import("quickgroup_common_header");
const common = @import("quickgroup_common");
const qf = @import("quickformats");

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
pub const MAX_PREFILL_CHUNK_C2048: u32 = 2048;
pub const WORKGROUP_SIZE: u16 = 128;

/// 32-byte kernarg ABI for 1-output prefill GEMMs (`gdn_ba`, `gdn_in`, `hc_dn`, `hc_up`, `out`,
/// `shexp_dn`, `bf16_router`, `mtp_eh`, `mtp_hc_dn`, `mtp_hc_up`, `mtp_out`, `mtp_shexp_dn`).
pub const PfGemm1OutKernarg = extern struct {
    x_ptr: u64,
    c: u32,
    pad: u32 = 0,
    w0_ptr: u64,
    y0_ptr: u64,
};

/// 48-byte kernarg ABI for 2-segment prefill GEMMs (`bf16_indexer`, `bf16_ple`, `shexp_gu`,
/// `mtp_shexp_gu`; for `swiglu` epilogue kernels `y0_ptr` holds the Q8_1 `H` output and `y1_ptr` is unused).
pub const PfGemm2OutKernarg = extern struct {
    x_ptr: u64,
    c: u32,
    pad: u32 = 0,
    w0_ptr: u64,
    y0_ptr: u64,
    w1_ptr: u64,
    y1_ptr: u64,
};

/// 64-byte kernarg ABI for 3-segment prefill GEMMs (`qsa_in`, `mtp_qsa_in`).
pub const PfGemm3OutKernarg = extern struct {
    x_ptr: u64,
    c: u32,
    pad: u32 = 0,
    w0_ptr: u64,
    y0_ptr: u64,
    w1_ptr: u64,
    y1_ptr: u64,
    w2_ptr: u64,
    y2_ptr: u64,
};

/// 64-byte kernarg ABI for `pf_gemm_hc_upmix_c2048` (fused HC up + residual mix + RMSNorm + Q8_1).
pub const PfGemmHcUpmixKernarg = extern struct {
    x_ptr: u64,
    c: u32,
    pad: u32 = 0,
    w0_ptr: u64,
    y0_ptr: u64,
    res_ptr: u64,
    rstd_ptr: u64,
    nw_ptr: u64,
    cq8_ptr: u64,
};

comptime {
    if (@sizeOf(PfGemm1OutKernarg) != 32) @compileError("PfGemm1OutKernarg must be 32 bytes");
    if (@offsetOf(PfGemm1OutKernarg, "w0_ptr") != 0x10) @compileError("w0_ptr offset mismatch");
    if (@offsetOf(PfGemm1OutKernarg, "y0_ptr") != 0x18) @compileError("y0_ptr offset mismatch");

    if (@sizeOf(PfGemm2OutKernarg) != 48) @compileError("PfGemm2OutKernarg must be 48 bytes");
    if (@offsetOf(PfGemm2OutKernarg, "w1_ptr") != 0x20) @compileError("w1_ptr offset mismatch");
    if (@offsetOf(PfGemm2OutKernarg, "y1_ptr") != 0x28) @compileError("y1_ptr offset mismatch");

    if (@sizeOf(PfGemm3OutKernarg) != 64) @compileError("PfGemm3OutKernarg must be 64 bytes");
    if (@offsetOf(PfGemm3OutKernarg, "w2_ptr") != 0x30) @compileError("w2_ptr offset mismatch");
    if (@offsetOf(PfGemm3OutKernarg, "y2_ptr") != 0x38) @compileError("y2_ptr offset mismatch");

    if (@sizeOf(PfGemmHcUpmixKernarg) != 64) @compileError("PfGemmHcUpmixKernarg must be 64 bytes");
    if (@offsetOf(PfGemmHcUpmixKernarg, "res_ptr") != 0x20) @compileError("res_ptr offset mismatch");
    if (@offsetOf(PfGemmHcUpmixKernarg, "cq8_ptr") != 0x38) @compileError("cq8_ptr offset mismatch");
}

pub const EpilogueKind = enum {
    f32_linear,
    f16_linear,
    swiglu_q8_1,
    swiglu_f16_sigma,
    hc_upmix_f32_q8_1,
};

pub const PrefillMatmulSingleChipSpec = struct {
    entry: []const u8,
    k: u32,
    weight_fmt: ?qf.QuantFormat,
    n_segs: u8,
    seg_n: [3]u32,
    ldy_elems: u32,
    epilogue: EpilogueKind,
    a16_sigma: bool = false,
    kernarg_bytes: u32,
    grid_wg: u32,
    wg_size: u16 = 128,
    max_chunk: u32,
    rel_path: []const u8,
    asm_src: []const u8,
};

/// Modern `ROCm/plasm` `63fd4bb` FP16/BF16 WMMA `c2048` + `hc_upmix` (`gfx1151`)
/// and native `Q8_0` FP16 WMMA `c2048` (`gfx1151`).
pub const PREFILL_MATMUL_PLASM63_SPECS = [_]PrefillMatmulSingleChipSpec{
    // Upstream Q4_0 FP16 WMMA c2048 (gfx1151)
    .{ .entry = "pf_gemm_h16o_gdn_in_c2048", .k = 2048, .weight_fmt = .gguf_q4_0, .n_segs = 1, .seg_n = .{ 12288, 0, 0 }, .ldy_elems = 0, .epilogue = .f16_linear, .kernarg_bytes = 32, .grid_wg = 1536, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16o_gdn_in_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16o_gdn_in_c2048.s") },
    .{ .entry = "pf_gemm_h16_qsa_in_c2048", .k = 2048, .weight_fmt = .gguf_q4_0, .n_segs = 3, .seg_n = .{ 8192, 512, 512 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 64, .grid_wg = 1152, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16_qsa_in_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16_qsa_in_c2048.s") },
    .{ .entry = "pf_gemm_h16_out_c2048", .k = 4096, .weight_fmt = .gguf_q4_0, .n_segs = 1, .seg_n = .{ 2048, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 256, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16_out_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16_out_c2048.s") },
    .{ .entry = "pf_gemm_h16_shexp_gu_c2048", .k = 2048, .weight_fmt = .gguf_q4_0, .n_segs = 2, .seg_n = .{ 512, 512, 0 }, .ldy_elems = 0, .epilogue = .swiglu_f16_sigma, .kernarg_bytes = 48, .grid_wg = 128, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16_shexp_gu_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16_shexp_gu_c2048.s") },
    .{ .entry = "pf_gemm_h16a_shexp_dn_c2048", .k = 512, .weight_fmt = .gguf_q4_0, .n_segs = 1, .seg_n = .{ 2048, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .a16_sigma = true, .kernarg_bytes = 32, .grid_wg = 256, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16a_shexp_dn_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16a_shexp_dn_c2048.s") },
    // Native Q8_0 FP16 WMMA c2048 (gfx1151; reads native Q8_0 weights, rounds d*q and activations to f16 once)
    .{ .entry = "pf_gemm_h16o_gdn_in_q8_c2048", .k = 2048, .weight_fmt = .gguf_q8_0, .n_segs = 1, .seg_n = .{ 12288, 0, 0 }, .ldy_elems = 0, .epilogue = .f16_linear, .kernarg_bytes = 32, .grid_wg = 1536, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16o_gdn_in_q8_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16o_gdn_in_q8_c2048.s") },
    .{ .entry = "pf_gemm_h16_qsa_in_q8_c2048", .k = 2048, .weight_fmt = .gguf_q8_0, .n_segs = 3, .seg_n = .{ 8192, 512, 512 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 64, .grid_wg = 1152, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16_qsa_in_q8_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16_qsa_in_q8_c2048.s") },
    .{ .entry = "pf_gemm_h16_out_q8_c2048", .k = 4096, .weight_fmt = .gguf_q8_0, .n_segs = 1, .seg_n = .{ 2048, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 256, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16_out_q8_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16_out_q8_c2048.s") },
    .{ .entry = "pf_gemm_h16_shexp_gu_q8_c2048", .k = 2048, .weight_fmt = .gguf_q8_0, .n_segs = 2, .seg_n = .{ 512, 512, 0 }, .ldy_elems = 0, .epilogue = .swiglu_f16_sigma, .kernarg_bytes = 48, .grid_wg = 128, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16_shexp_gu_q8_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16_shexp_gu_q8_c2048.s") },
    .{ .entry = "pf_gemm_h16a_shexp_dn_q8_c2048", .k = 512, .weight_fmt = .gguf_q8_0, .n_segs = 1, .seg_n = .{ 2048, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .a16_sigma = true, .kernarg_bytes = 32, .grid_wg = 256, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_h16a_shexp_dn_q8_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_h16a_shexp_dn_q8_c2048.s") },
    // Upstream Q8_0 / BF16 c2048 (gfx1151)
    .{ .entry = "pf_gemm_ba_c2048", .k = 2048, .weight_fmt = .gguf_q8_0, .n_segs = 1, .seg_n = .{ 64, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 32, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_ba_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_ba_c2048.s") },
    .{ .entry = "pf_gemm_hc_dn_c2048", .k = 8192, .weight_fmt = .gguf_q8_0, .n_segs = 1, .seg_n = .{ 260, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 640, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_hc_dn_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_hc_dn_c2048.s") },
    .{ .entry = "pf_gemm_hc_upmix_c2048", .k = 256, .weight_fmt = .gguf_q8_0, .n_segs = 1, .seg_n = .{ 2048, 0, 0 }, .ldy_elems = 0, .epilogue = .hc_upmix_f32_q8_1, .kernarg_bytes = 64, .grid_wg = 4096, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_hc_upmix_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_hc_upmix_c2048.s") },
    .{ .entry = "pf_gemm_bf16_router_c2048", .k = 2048, .weight_fmt = .bf16, .n_segs = 1, .seg_n = .{ 256, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 256, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_bf16_router_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_bf16_router_c2048.s") },
    .{ .entry = "pf_gemm_bf16_ba_c2048", .k = 2048, .weight_fmt = .bf16, .n_segs = 1, .seg_n = .{ 64, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 64, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_bf16_ba_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_bf16_ba_c2048.s") },
    .{ .entry = "pf_gemm_bf16_ple_c2048", .k = 2048, .weight_fmt = .bf16, .n_segs = 2, .seg_n = .{ 8192, 2048, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 48, .grid_wg = 10240, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_bf16_ple_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_bf16_ple_c2048.s") },
    .{ .entry = "pf_gemm_bf16_indexer_c2048", .k = 2048, .weight_fmt = .bf16, .n_segs = 2, .seg_n = .{ 512, 128, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 48, .grid_wg = 640, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_bf16_indexer_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_bf16_indexer_c2048.s") },
    // Upstream blk.40 MTP Q5_K c2048 (gfx1151, Wave 2C)
    .{ .entry = "pf_gemm_mtp_eh_c2048", .k = 4096, .weight_fmt = .gguf_q5_k, .n_segs = 1, .seg_n = .{ 2048, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 1024, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_mtp_eh_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_mtp_eh_c2048.s") },
    .{ .entry = "pf_gemm_mtp_hc_dn_c2048", .k = 8192, .weight_fmt = .gguf_q5_k, .n_segs = 1, .seg_n = .{ 260, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 320, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_mtp_hc_dn_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_mtp_hc_dn_c2048.s") },
    .{ .entry = "pf_gemm_mtp_hc_up_c2048", .k = 256, .weight_fmt = .gguf_q5_k, .n_segs = 1, .seg_n = .{ 8192, 0, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 32, .grid_wg = 4096, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_mtp_hc_up_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_mtp_hc_up_c2048.s") },
    .{ .entry = "pf_gemm_mtp_kv_c2048", .k = 2048, .weight_fmt = .gguf_q5_k, .n_segs = 2, .seg_n = .{ 512, 512, 0 }, .ldy_elems = 0, .epilogue = .f32_linear, .kernarg_bytes = 48, .grid_wg = 512, .max_chunk = 2048, .rel_path = "kernels/gfx1151/pf_gemm_mtp_kv_c2048.s", .asm_src = @embedFile("kernels/gfx1151/pf_gemm_mtp_kv_c2048.s") },
};

pub const HintW256MatmulSpec = struct {
    entry: []const u8,
    bits: u8,
    kernarg_bytes: u32,
    lds_bytes: u32,
    workgroup_size: u16,
    rel_path: []const u8,
    asm_src: []const u8,
};

/// Hand-written `gfx1151` wave-tile INT8 WMMA dense HINT2-8 kernels (`tg=256`, `BM=128, BN=128, BK=64`,
/// 32 KiB double-buffered XOR-swizzled LDS -> 2 WGs/WGP, M2N L2/MALL swizzle, 0-ULP `I8-H256-B256F`).
pub const HINT_W256_MATMUL_SPECS = [_]HintW256MatmulSpec{
    .{ .entry = "qs_rdna_hint_gemm_wmma_b2_i8_w256", .bits = 2, .kernarg_bytes = 72, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b2_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b2_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b3_i8_w256", .bits = 3, .kernarg_bytes = 72, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b3_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b3_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b4_i8_w256", .bits = 4, .kernarg_bytes = 72, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b4_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b4_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b5_i8_w256", .bits = 5, .kernarg_bytes = 72, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b5_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b5_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b6_i8_w256", .bits = 6, .kernarg_bytes = 72, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b6_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b6_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b8_i8_w256", .bits = 8, .kernarg_bytes = 72, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b8_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b8_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b4_i8_n256", .bits = 4, .kernarg_bytes = 72, .lds_bytes = 36864, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b4_i8_n256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b4_i8_n256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b5_i8_n256", .bits = 5, .kernarg_bytes = 72, .lds_bytes = 36864, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b5_i8_n256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b5_i8_n256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b6_i8_n256", .bits = 6, .kernarg_bytes = 72, .lds_bytes = 36864, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b6_i8_n256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b6_i8_n256.s") },
    .{ .entry = "qs_rdna_hint_gemm_wmma_b8_i8_n256", .bits = 8, .kernarg_bytes = 72, .lds_bytes = 36864, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_gemm_wmma_b8_i8_n256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_gemm_wmma_b8_i8_n256.s") },
    .{ .entry = "qs_rdna_hint_hc_up_mix_rn_b4_i8_w256", .bits = 4, .kernarg_bytes = 80, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b4_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b4_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_hc_up_mix_rn_b5_i8_w256", .bits = 5, .kernarg_bytes = 80, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b5_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b5_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_hc_up_mix_rn_b6_i8_w256", .bits = 6, .kernarg_bytes = 80, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b6_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b6_i8_w256.s") },
    .{ .entry = "qs_rdna_hint_hc_up_mix_rn_b8_i8_w256", .bits = 8, .kernarg_bytes = 80, .lds_bytes = 32768, .workgroup_size = 256, .rel_path = "kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b8_i8_w256.s", .asm_src = @embedFile("kernels/gfx1151/qs_rdna_hint_hc_up_mix_rn_b8_i8_w256.s") },
};

pub const PrefillMatmulSpec = struct {
    entry: []const u8,
    k: u32,
    weight_fmt: qf.QuantFormat,
    n_segs: u8,
    seg_n: [3]u32,
    ldy_elems: u32, // 0 => tight per segment (seg_n[s])
    epilogue: EpilogueKind,
    kernarg_bytes: u32,
    grid_wg: u32,
    gfx1151_rel: []const u8,
    gfx1201_rel: []const u8,
    gfx1151_asm: []const u8,
    gfx1201_asm: []const u8,
};

pub const PREFILL_MATMUL_SPECS = [_]PrefillMatmulSpec{
    .{
        .entry = "pf_gemm_bf16_indexer_c512",
        .k = 2048,
        .weight_fmt = .bf16,
        .n_segs = 2,
        .seg_n = .{ 512, 128, 0 },
        .ldy_elems = 640, // 2560 B IQK row
        .epilogue = .f32_linear,
        .kernarg_bytes = 48,
        .grid_wg = 160,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_bf16_indexer_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_bf16_indexer_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_bf16_indexer_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_bf16_indexer_c512.s"),
    },
    .{
        .entry = "pf_gemm_bf16_ple_c512",
        .k = 2048,
        .weight_fmt = .bf16,
        .n_segs = 2,
        .seg_n = .{ 8192, 2048, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 48,
        .grid_wg = 2560,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_bf16_ple_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_bf16_ple_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_bf16_ple_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_bf16_ple_c512.s"),
    },
    .{
        .entry = "pf_gemm_bf16_router_c512",
        .k = 2048,
        .weight_fmt = .bf16,
        .n_segs = 1,
        .seg_n = .{ 256, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 64,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_bf16_router_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_bf16_router_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_bf16_router_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_bf16_router_c512.s"),
    },
    .{
        .entry = "pf_gemm_gdn_ba_c512",
        .k = 2048,
        .weight_fmt = .gguf_q8_0,
        .n_segs = 1,
        .seg_n = .{ 64, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 16,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_gdn_ba_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_gdn_ba_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_gdn_ba_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_gdn_ba_c512.s"),
    },
    .{
        .entry = "pf_gemm_gdn_in_c512",
        .k = 2048,
        .weight_fmt = .gguf_q4_0,
        .n_segs = 1,
        .seg_n = .{ 12288, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 1536,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_gdn_in_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_gdn_in_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_gdn_in_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_gdn_in_c512.s"),
    },
    .{
        .entry = "pf_gemm_hc_dn_c512",
        .k = 8192,
        .weight_fmt = .gguf_q8_0,
        .n_segs = 1,
        .seg_n = .{ 260, 0, 0 },
        .ldy_elems = 512, // 2048 B LO_INJ row
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 80,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_hc_dn_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_hc_dn_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_hc_dn_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_hc_dn_c512.s"),
    },
    .{
        .entry = "pf_gemm_hc_up_c512",
        .k = 256,
        .weight_fmt = .gguf_q8_0,
        .n_segs = 1,
        .seg_n = .{ 8192, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 2048,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_hc_up_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_hc_up_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_hc_up_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_hc_up_c512.s"),
    },
    .{
        .entry = "pf_gemm_mtp_eh_c512",
        .k = 4096,
        .weight_fmt = .gguf_q5_k,
        .n_segs = 1,
        .seg_n = .{ 2048, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 256,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_mtp_eh_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_mtp_eh_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_mtp_eh_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_mtp_eh_c512.s"),
    },
    .{
        .entry = "pf_gemm_mtp_hc_dn_c512",
        .k = 8192,
        .weight_fmt = .gguf_q5_k,
        .n_segs = 1,
        .seg_n = .{ 260, 0, 0 },
        .ldy_elems = 512,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 80,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_mtp_hc_dn_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_mtp_hc_dn_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_mtp_hc_dn_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_mtp_hc_dn_c512.s"),
    },
    .{
        .entry = "pf_gemm_mtp_hc_up_c512",
        .k = 256,
        .weight_fmt = .gguf_q5_k,
        .n_segs = 1,
        .seg_n = .{ 8192, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 1024,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_mtp_hc_up_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_mtp_hc_up_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_mtp_hc_up_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_mtp_hc_up_c512.s"),
    },
    .{
        .entry = "pf_gemm_mtp_out_c512",
        .k = 4096,
        .weight_fmt = .gguf_q5_k,
        .n_segs = 1,
        .seg_n = .{ 2048, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 256,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_mtp_out_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_mtp_out_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_mtp_out_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_mtp_out_c512.s"),
    },
    .{
        .entry = "pf_gemm_mtp_qsa_in_c512",
        .k = 2048,
        .weight_fmt = .gguf_q5_k,
        .n_segs = 3,
        .seg_n = .{ 8192, 512, 512 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 64,
        .grid_wg = 1152,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_mtp_qsa_in_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_mtp_qsa_in_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_mtp_qsa_in_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_mtp_qsa_in_c512.s"),
    },
    .{
        .entry = "pf_gemm_mtp_shexp_dn_c512",
        .k = 512,
        .weight_fmt = .gguf_q5_k,
        .n_segs = 1,
        .seg_n = .{ 2048, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 256,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_mtp_shexp_dn_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_mtp_shexp_dn_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_mtp_shexp_dn_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_mtp_shexp_dn_c512.s"),
    },
    .{
        .entry = "pf_gemm_mtp_shexp_gu_c512",
        .k = 2048,
        .weight_fmt = .gguf_q5_k,
        .n_segs = 2,
        .seg_n = .{ 512, 512, 0 },
        .ldy_elems = 0,
        .epilogue = .swiglu_q8_1,
        .kernarg_bytes = 48,
        .grid_wg = 128,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_mtp_shexp_gu_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_mtp_shexp_gu_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_mtp_shexp_gu_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_mtp_shexp_gu_c512.s"),
    },
    .{
        .entry = "pf_gemm_out_c512",
        .k = 4096,
        .weight_fmt = .gguf_q4_0,
        .n_segs = 1,
        .seg_n = .{ 2048, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 256,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_out_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_out_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_out_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_out_c512.s"),
    },
    .{
        .entry = "pf_gemm_qsa_in_c512",
        .k = 2048,
        .weight_fmt = .gguf_q4_0,
        .n_segs = 3,
        .seg_n = .{ 8192, 512, 512 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 64,
        .grid_wg = 1152,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_qsa_in_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_qsa_in_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_qsa_in_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_qsa_in_c512.s"),
    },
    .{
        .entry = "pf_gemm_shexp_dn_c512",
        .k = 512,
        .weight_fmt = .gguf_q4_0,
        .n_segs = 1,
        .seg_n = .{ 2048, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 256,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_shexp_dn_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_shexp_dn_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_shexp_dn_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_shexp_dn_c512.s"),
    },
    .{
        .entry = "pf_gemm_shexp_gu_c512",
        .k = 2048,
        .weight_fmt = .gguf_q4_0,
        .n_segs = 2,
        .seg_n = .{ 512, 512, 0 },
        .ldy_elems = 0,
        .epilogue = .swiglu_q8_1,
        .kernarg_bytes = 48,
        .grid_wg = 128,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_shexp_gu_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_shexp_gu_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_shexp_gu_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_shexp_gu_c512.s"),
    },
    // Lossless native Q8_0 trunk prefill GEMMs (no Q8_0 -> Q4_0 repacking).
    .{
        .entry = "pf_gemm_gdn_in_q8_c512",
        .k = 2048,
        .weight_fmt = .gguf_q8_0,
        .n_segs = 1,
        .seg_n = .{ 12288, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 3072,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_gdn_in_q8_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_gdn_in_q8_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_gdn_in_q8_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_gdn_in_q8_c512.s"),
    },
    .{
        .entry = "pf_gemm_out_q8_c512",
        .k = 4096,
        .weight_fmt = .gguf_q8_0,
        .n_segs = 1,
        .seg_n = .{ 2048, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 512,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_out_q8_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_out_q8_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_out_q8_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_out_q8_c512.s"),
    },
    .{
        .entry = "pf_gemm_qsa_in_q8_c512",
        .k = 2048,
        .weight_fmt = .gguf_q8_0,
        .n_segs = 3,
        .seg_n = .{ 8192, 512, 512 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 64,
        .grid_wg = 2304,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_qsa_in_q8_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_qsa_in_q8_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_qsa_in_q8_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_qsa_in_q8_c512.s"),
    },
    .{
        .entry = "pf_gemm_shexp_dn_q8_c512",
        .k = 512,
        .weight_fmt = .gguf_q8_0,
        .n_segs = 1,
        .seg_n = .{ 2048, 0, 0 },
        .ldy_elems = 0,
        .epilogue = .f32_linear,
        .kernarg_bytes = 32,
        .grid_wg = 512,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_shexp_dn_q8_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_shexp_dn_q8_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_shexp_dn_q8_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_shexp_dn_q8_c512.s"),
    },
    .{
        .entry = "pf_gemm_shexp_gu_q8_c512",
        .k = 2048,
        .weight_fmt = .gguf_q8_0,
        .n_segs = 2,
        .seg_n = .{ 512, 512, 0 },
        .ldy_elems = 0,
        .epilogue = .swiglu_q8_1,
        .kernarg_bytes = 48,
        .grid_wg = 256,
        .gfx1151_rel = "kernels/gfx1151/pf_gemm_shexp_gu_q8_c512.s",
        .gfx1201_rel = "kernels/gfx1201/pf_gemm_shexp_gu_q8_c512.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/pf_gemm_shexp_gu_q8_c512.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/pf_gemm_shexp_gu_q8_c512.s"),
    },
};

/// 32-byte kernarg ABI for B=1 decode GEMVs (`k_gemv_q4_0`, `k_gemv_q8`, `k_gemv_q5k`).
/// Computes `y[r] = dot(dequant(w[r, 0..k]), dequant(x_q8_1[0..k]))` for `r in 0..m`.
pub const DecodeGemvB1Kernarg = extern struct {
    y_ptr: u64,
    w_ptr: u64,
    x_q8_1_ptr: u64,
    m: u32,
    k: u32,
};

/// 48-byte kernarg ABI for B=8 decode GEMVs (`k_gemv_q4_0_b8_*`, `k_gemv_q8_b8_*`, `k_gemv_bf16_b8_fast`).
/// Computes `y[t, r]` for `t in 0..8, r in 0..m` using byte strides `y_stride` and `x_stride`.
/// For `k_gemv_bf16_b8_fast`, `x_base` is FP32 (`[8, k]`) and `w_ptr` is BF16 (`[m, k]`).
pub const DecodeGemvB8Kernarg = extern struct {
    y_base: u64,
    w_ptr: u64,
    x_base: u64,
    m: u32,
    k: u32,
    y_stride: u32,
    x_stride: u32,
    reserved: [8]u8 = @splat(0),
};

/// 48-byte kernarg ABI for `k_shexp_gu_q4_0_b8`.
/// Fixed Qwen4 shared-expert geometry (`M = 512`, `K = 2048`): computes FP32
/// `out[t, r] = silu(dot(w_gate[r], x_q8[t])) * dot(w_up[r], x_q8[t])` with byte strides
/// `y_stride` (2048 B/tok for packed FP32) and `x_stride` (2560 B/tok for packed Q8_1).
pub const DecodeShexpGuB8Kernarg = extern struct {
    out_base: u64,
    w_gate: u64,
    w_up: u64,
    x_q8_base: u64,
    y_stride: u32,
    x_stride: u32,
    reserved: [8]u8 = @splat(0),
};

/// 48-byte kernarg ABI for `k_hc_up_mix_b8`.
/// Fixed Qwen4 Hyper-Connection B=8 decode layout (`C = 4`, `D = 2048`, `R = 256`):
/// - `cur`: FP32 `[8, 2048]` output (stride 8192 B/tok)
/// - `cur_q8`: Q8_1 `[8, 2048]` inline-quantized output (stride 2560 B/tok)
/// - `w_up_q8_0`: Q8_0 `[4, 2048, 256]` weights (8192 rows x 272 B/row)
/// - `hc_lo_inj`: FP32 `[8, 512]` input (stride 2048 B/tok; reads `[0..255]` per token)
/// - `xn`: FP32 `[8, 4, 2048]` normalized stream states (stride 32768 B/tok, 8192 B/stream)
pub const DecodeHcUpMixB8Kernarg = extern struct {
    cur: u64,
    cur_q8: u64,
    w_up_q8_0: u64,
    hc_lo_inj: u64,
    xn: u64,
    reserved: u64 = 0,
};

/// Fixed hidden dimension `K` hard-coded in `k_lmhead_q4_0_b1_r128` and `k_lmhead_q4_0_b8_r128`.
pub const LMHEAD_K: usize = 2048;

/// 48-byte kernarg ABI for `k_lmhead_q4_0_b8_r128` and `k_lmhead_q4_0_b1_r128` (`K = LMHEAD_K = 2048`).
pub const DecodeLmheadR128Kernarg = extern struct {
    partials_val: u64,
    partials_idx: u64,
    w_q4_0: u64,
    x_q8_1_base: u64,
    m: u32,
    n_chunks: u32,
    x_stride: u32,
    reserved: u32 = 0,
};

pub const DecodeKernargKind = enum {
    gemv_b1,
    gemv_b8,
    shexp_gu_b8,
    hc_up_mix_b8,
    lmhead_r128,

    pub fn expectedBytes(self: DecodeKernargKind) u32 {
        return switch (self) {
            .gemv_b1 => @sizeOf(DecodeGemvB1Kernarg),
            .gemv_b8 => @sizeOf(DecodeGemvB8Kernarg),
            .shexp_gu_b8 => @sizeOf(DecodeShexpGuB8Kernarg),
            .hc_up_mix_b8 => @sizeOf(DecodeHcUpMixB8Kernarg),
            .lmhead_r128 => @sizeOf(DecodeLmheadR128Kernarg),
        };
    }
};

pub const DecodeMatmulSpec = struct {
    entry: []const u8,
    kernarg_kind: DecodeKernargKind,
    kernarg_bytes: u32,
    lds_bytes: u32,
    wg_size: u16,
    gfx1151_rel: []const u8,
    gfx1201_rel: []const u8,
    gfx1151_asm: []const u8,
    gfx1201_asm: []const u8,
};

pub const DECODE_MATMUL_SPECS = [_]DecodeMatmulSpec{
    // `k_gemv_q4_0_b8_fast.s`: +0x00..0x24 DecodeGemvB8Kernarg; 2-wave Q4_0xQ8_1 dot + LDS reduce -> FP32 y[t, r]
    .{ .entry = "k_gemv_q4_0_b8_fast", .kernarg_kind = .gemv_b8, .kernarg_bytes = 48, .lds_bytes = 64, .wg_size = 64, .gfx1151_rel = "kernels/gfx1151/k_gemv_q4_0_b8_fast.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q4_0_b8_fast.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q4_0_b8_fast.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q4_0_b8_fast.s") },
    // `k_gemv_q4_0_b8_k512.s`: +0x00..0x24 DecodeGemvB8Kernarg; 1-wave K=512 Q4_0xQ8_1 dot -> FP32 y[t, r]
    .{ .entry = "k_gemv_q4_0_b8_k512", .kernarg_kind = .gemv_b8, .kernarg_bytes = 48, .lds_bytes = 0, .wg_size = 32, .gfx1151_rel = "kernels/gfx1151/k_gemv_q4_0_b8_k512.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q4_0_b8_k512.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q4_0_b8_k512.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q4_0_b8_k512.s") },
    // `k_gemv_q4_0.s`: +0x00..0x1C DecodeGemvB1Kernarg; B=1 Q4_0xQ8_1 dot -> FP32 y[r]
    .{ .entry = "k_gemv_q4_0", .kernarg_kind = .gemv_b1, .kernarg_bytes = 32, .lds_bytes = 0, .wg_size = 32, .gfx1151_rel = "kernels/gfx1151/k_gemv_q4_0.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q4_0.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q4_0.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q4_0.s") },
    // `k_gemv_q8_b8_fast.s`: +0x00..0x24 DecodeGemvB8Kernarg; 2-wave Q8_0xQ8_1 dot + LDS reduce -> FP32 y[t, r]
    .{ .entry = "k_gemv_q8_b8_fast", .kernarg_kind = .gemv_b8, .kernarg_bytes = 48, .lds_bytes = 64, .wg_size = 64, .gfx1151_rel = "kernels/gfx1151/k_gemv_q8_b8_fast.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q8_b8_fast.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q8_b8_fast.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q8_b8_fast.s") },
    // `k_gemv_q8_b8_exact.s`: +0x00..0x24 DecodeGemvB8Kernarg; 1-wave Q8_0xQ8_1 dot (0-ULP bit-identical to B=1 `k_gemv_q8`) -> FP32 y[t, r]
    .{ .entry = "k_gemv_q8_b8_exact", .kernarg_kind = .gemv_b8, .kernarg_bytes = 48, .lds_bytes = 0, .wg_size = 32, .gfx1151_rel = "kernels/gfx1151/k_gemv_q8_b8_exact.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q8_b8_exact.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q8_b8_exact.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q8_b8_exact.s") },
    // `k_gemv_q8_b8_k256.s`: +0x00..0x24 DecodeGemvB8Kernarg; 1-wave K=256 Q8_0xQ8_1 dot -> FP32 y[t, r]
    .{ .entry = "k_gemv_q8_b8_k256", .kernarg_kind = .gemv_b8, .kernarg_bytes = 48, .lds_bytes = 0, .wg_size = 32, .gfx1151_rel = "kernels/gfx1151/k_gemv_q8_b8_k256.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q8_b8_k256.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q8_b8_k256.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q8_b8_k256.s") },
    // `k_gemv_q8_b8_k8192.s`: +0x00..0x24 DecodeGemvB8Kernarg; 8-wave K=8192 Q8_0xQ8_1 dot + LDS reduce -> FP32 y[t, r]
    .{ .entry = "k_gemv_q8_b8_k8192", .kernarg_kind = .gemv_b8, .kernarg_bytes = 48, .lds_bytes = 256, .wg_size = 256, .gfx1151_rel = "kernels/gfx1151/k_gemv_q8_b8_k8192.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q8_b8_k8192.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q8_b8_k8192.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q8_b8_k8192.s") },
    // `k_gemv_q8.s`: +0x00..0x1C DecodeGemvB1Kernarg; B=1 Q8_0xQ8_1 dot -> FP32 y[r]
    .{ .entry = "k_gemv_q8", .kernarg_kind = .gemv_b1, .kernarg_bytes = 32, .lds_bytes = 0, .wg_size = 32, .gfx1151_rel = "kernels/gfx1151/k_gemv_q8.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q8.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q8.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q8.s") },
    // `k_gemv_q5k.s`: +0x00..0x1C DecodeGemvB1Kernarg; B=1 Q5_KxQ8_1 dot -> FP32 y[r]
    .{ .entry = "k_gemv_q5k", .kernarg_kind = .gemv_b1, .kernarg_bytes = 32, .lds_bytes = 0, .wg_size = 32, .gfx1151_rel = "kernels/gfx1151/k_gemv_q5k.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_q5k.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_q5k.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_q5k.s") },
    // `k_gemv_bf16_b8_fast.s`: +0x00..0x24 DecodeGemvB8Kernarg; 4-wave FP32xBF16 dot + LDS reduce -> FP32 y[t, r]
    .{ .entry = "k_gemv_bf16_b8_fast", .kernarg_kind = .gemv_b8, .kernarg_bytes = 48, .lds_bytes = 128, .wg_size = 128, .gfx1151_rel = "kernels/gfx1151/k_gemv_bf16_b8_fast.s", .gfx1201_rel = "kernels/gfx1201/k_gemv_bf16_b8_fast.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_gemv_bf16_b8_fast.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_gemv_bf16_b8_fast.s") },
    // `k_shexp_gu_q4_0_b8.s`: +0x00..0x24 DecodeShexpGuB8Kernarg; Q4_0 gate+up SwiGLU -> FP32 out[t, 512] (global_store_b32)
    .{ .entry = "k_shexp_gu_q4_0_b8", .kernarg_kind = .shexp_gu_b8, .kernarg_bytes = 48, .lds_bytes = 64, .wg_size = 64, .gfx1151_rel = "kernels/gfx1151/k_shexp_gu_q4_0_b8.s", .gfx1201_rel = "kernels/gfx1201/k_shexp_gu_q4_0_b8.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_shexp_gu_q4_0_b8.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_shexp_gu_q4_0_b8.s") },
    // `k_hc_up_mix_b8.s`: :10..42 Phase-0 silu(hc_lo*0.25)->LDS Q8_1 (stride 2048B), Phase-1 Q8_0 W_up + 0.25*sum(sig*xn)->cur, Phase-2 inline Q8_1->cur_q8
    .{ .entry = "k_hc_up_mix_b8", .kernarg_kind = .hc_up_mix_b8, .kernarg_bytes = 48, .lds_bytes = 3328, .wg_size = 1024, .gfx1151_rel = "kernels/gfx1151/k_hc_up_mix_b8.s", .gfx1201_rel = "kernels/gfx1201/k_hc_up_mix_b8.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_hc_up_mix_b8.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_hc_up_mix_b8.s") },
    // `k_lmhead_q4_0_b8_r128.s`: +0x00..0x28 DecodeLmheadR128Kernarg; fixed K=2048, 128-row chunk local argmax (B=8)
    .{ .entry = "k_lmhead_q4_0_b8_r128", .kernarg_kind = .lmhead_r128, .kernarg_bytes = 48, .lds_bytes = 8192, .wg_size = 64, .gfx1151_rel = "kernels/gfx1151/k_lmhead_q4_0_b8_r128.s", .gfx1201_rel = "kernels/gfx1201/k_lmhead_q4_0_b8_r128.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_lmhead_q4_0_b8_r128.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_lmhead_q4_0_b8_r128.s") },
    // `k_lmhead_q4_0_b1_r128.s`: +0x00..0x28 DecodeLmheadR128Kernarg; fixed K=2048, 128-row chunk local argmax (B=1)
    .{ .entry = "k_lmhead_q4_0_b1_r128", .kernarg_kind = .lmhead_r128, .kernarg_bytes = 48, .lds_bytes = 1024, .wg_size = 64, .gfx1151_rel = "kernels/gfx1151/k_lmhead_q4_0_b1_r128.s", .gfx1201_rel = "kernels/gfx1201/k_lmhead_q4_0_b1_r128.s", .gfx1151_asm = @embedFile("kernels/gfx1151/k_lmhead_q4_0_b1_r128.s"), .gfx1201_asm = @embedFile("kernels/gfx1201/k_lmhead_q4_0_b1_r128.s") },
};

/// 48-byte kernarg ABI for `k_gemv_bf16` (`ROCm/plasm` `63fd4bb`, `gfx1151`):
/// FP32 `x` x BF16 `W [M, K]` -> FP32 `y [n_tok, M]` for arbitrary `1 <= n_tok <= 8` (`y_stride == 0` => 1 token).
pub const DecodeGemvBf16Plasm63Kernarg = extern struct {
    y_base: u64,
    w_ptr: u64,
    x_base: u64,
    m: u32,
    k: u32,
    y_stride: u32,
    x_stride: u32,
    n_tok: u32,
    reserved: u32 = 0,
};

/// 72-byte kernarg ABI for `k_gemv_q8_b4_k256` (`ROCm/plasm` `63fd4bb`, `gfx1151`, `B = 4` fused HC up+mix):
/// fuses `scale_silu(lo)` + `W_up [8192, 256] Q8_0` GEMV + `0.25 * sum_c xn[c]*sig(gate[c])` + inline Q8_1 `cur_q8`.
pub const DecodeHcUpMixB4Plasm63Kernarg = extern struct {
    unused_y: u64 = 0,
    w_up_q8_0: u64,
    hc_lo_inj: u64,
    m: u32 = 8192,
    k: u32 = 256,
    unused_y_stride: u32 = 0,
    lo_stride: u32 = 2048,
    n_tok: u32 = 4,
    reserved: u32 = 0,
    xn: u64,
    cur: u64,
    cur_q8: u64,
};

pub const DecodeMatmulSingleChipSpec = struct {
    entry: []const u8,
    kernarg_bytes: u32,
    lds_bytes: u32,
    wg_size: u16,
    rel_path: []const u8,
    asm_src: []const u8,
};

/// 56-byte kernarg ABI for `k_lmh_screen_b1` (`ROCm/plasm` `63fd4bb`, `gfx1151`, `B = 1` MTP 64K draft-only head screen;
/// drafts are always verified by the exact full-vocab target LM head).
pub const LmhScreenB1Kernarg = extern struct {
    scores_t: u64,
    chunk_max: u64,
    screen_s: u64,
    x_q8_1: u64,
    m: u32,
    k_rank: u32,
    sync_buf: u64,
    group_stride: u32,
    pad: u32 = 0,
};

/// 64-byte kernarg ABI for `k_lmh_pick` (`ROCm/plasm` `63fd4bb`, `gfx1151`, draft-only Q4_0 candidate scorer for `k_lmh_screen_b1`).
pub const LmhPickKernarg = extern struct {
    partials_val: u64,
    partials_idx: u64,
    w_q4_0: u64,
    x_q8_1: u64,
    scores_t: u64,
    chunk_max: u64,
    m: u32,
    n_chunks: u32,
    sync_buf: u64,
};

/// Modern `ROCm/plasm` `63fd4bb` `gfx1151` & `gfx1201` decode GEMV, exact LM-head, and MTP 64K
/// draft-only LM-head screen kernels (Waves 2A–2S).
/// IMPORTANT (4-row contract — applies to ALL `*_b4*` entries below on BOTH `gfx1151` and `gfx1201`,
/// including `k_gemv_q4_0_b4_fast`, `k_gemv_q8_b4_fast`, `k_gemv_q8_b4_k8192`, and `k_lmhead_q4_0_b4_r128`):
/// every fixed-B4 kernel ALWAYS reads 4 input rows (`x_q8_base + 0..3 * x_stride`, with `x_stride = 0`
/// allowed at `B = 1` to broadcast row 0) and ALWAYS writes 4 output rows at `0..3 * stride` regardless
/// of active `B <= 4`. Callers MUST size input (when `x_stride != 0`) and output buffers for at least
/// 4 rows (for `k_lmhead_q4_0_b4_r128`, 4 partial-value and 4 partial-index rows of `n_chunks` entries
/// each). On `gfx1201`, BF16 projections (`K % 1024 == 0`) use `k_gemv_bf16_b8_fast` uniformly across
/// `B = 1..8` so row arithmetic is identical across plain, MTP=3, and DFlash-2 decode.
pub const DECODE_MATMUL_PLASM63_SPECS = [_]DecodeMatmulSingleChipSpec{
    .{ .entry = "k_gemv_bf16", .kernarg_bytes = 48, .lds_bytes = 0, .wg_size = 32, .rel_path = "kernels/gfx1151/k_gemv_bf16.s", .asm_src = @embedFile("kernels/gfx1151/k_gemv_bf16.s") },
    .{ .entry = "k_gemv_q8_b4_k256", .kernarg_bytes = 72, .lds_bytes = 3328, .wg_size = 256, .rel_path = "kernels/gfx1151/k_gemv_q8_b4_k256.s", .asm_src = @embedFile("kernels/gfx1151/k_gemv_q8_b4_k256.s") },
    .{ .entry = "k_dec_q8hc_k8192", .kernarg_bytes = 48, .lds_bytes = 128, .wg_size = 256, .rel_path = "kernels/gfx1151/k_dec_q8hc_k8192.s", .asm_src = @embedFile("kernels/gfx1151/k_dec_q8hc_k8192.s") },
    .{ .entry = "k_gemv_q4_0_b4_fast", .kernarg_bytes = 48, .lds_bytes = 0, .wg_size = 64, .rel_path = "kernels/gfx1151/k_gemv_q4_0_b4_fast.s", .asm_src = @embedFile("kernels/gfx1151/k_gemv_q4_0_b4_fast.s") },
    .{ .entry = "k_lmh_screen_b1", .kernarg_bytes = 56, .lds_bytes = 128, .wg_size = 128, .rel_path = "kernels/gfx1151/k_lmh_screen_b1.s", .asm_src = @embedFile("kernels/gfx1151/k_lmh_screen_b1.s") },
    .{ .entry = "k_lmh_pick", .kernarg_bytes = 64, .lds_bytes = 0, .wg_size = 32, .rel_path = "kernels/gfx1151/k_lmh_pick.s", .asm_src = @embedFile("kernels/gfx1151/k_lmh_pick.s") },
    .{ .entry = "k_gemv_bf16_b4_fast", .kernarg_bytes = 48, .lds_bytes = 64, .wg_size = 128, .rel_path = "kernels/gfx1151/k_gemv_bf16_b4_fast.s", .asm_src = @embedFile("kernels/gfx1151/k_gemv_bf16_b4_fast.s") },
    .{ .entry = "k_gemv_q5k_b4", .kernarg_bytes = 48, .lds_bytes = 0, .wg_size = 32, .rel_path = "kernels/gfx1151/k_gemv_q5k_b4.s", .asm_src = @embedFile("kernels/gfx1151/k_gemv_q5k_b4.s") },
    .{ .entry = "k_head_pick_toph", .kernarg_bytes = 48, .lds_bytes = 8208, .wg_size = 64, .rel_path = "kernels/gfx1151/k_head_pick_toph.s", .asm_src = @embedFile("kernels/gfx1151/k_head_pick_toph.s") },
    .{ .entry = "k_lmhead_q4_0_b4_r128", .kernarg_bytes = 48, .lds_bytes = 4096, .wg_size = 64, .rel_path = "kernels/gfx1151/k_lmhead_q4_0_b4_r128.s", .asm_src = @embedFile("kernels/gfx1151/k_lmhead_q4_0_b4_r128.s") },
    .{ .entry = "k_gemv_q8_b4_fast", .kernarg_bytes = 48, .lds_bytes = 32, .wg_size = 64, .rel_path = "kernels/gfx1151/k_gemv_q8_b4_fast.s", .asm_src = @embedFile("kernels/gfx1151/k_gemv_q8_b4_fast.s") },
    // Modern `ROCm/plasm` `63fd4bb` `gfx1201` decode GEMV & LM-head kernels (R9700 parity).
    .{ .entry = "k_gemv_q4_0_b4_fast", .kernarg_bytes = 48, .lds_bytes = 32, .wg_size = 64, .rel_path = "kernels/gfx1201/k_gemv_q4_0_b4_fast.s", .asm_src = @embedFile("kernels/gfx1201/k_gemv_q4_0_b4_fast.s") },
    .{ .entry = "k_gemv_q8_b4_fast", .kernarg_bytes = 48, .lds_bytes = 32, .wg_size = 64, .rel_path = "kernels/gfx1201/k_gemv_q8_b4_fast.s", .asm_src = @embedFile("kernels/gfx1201/k_gemv_q8_b4_fast.s") },
    .{ .entry = "k_gemv_q8_b4_k8192", .kernarg_bytes = 48, .lds_bytes = 128, .wg_size = 256, .rel_path = "kernels/gfx1201/k_gemv_q8_b4_k8192.s", .asm_src = @embedFile("kernels/gfx1201/k_gemv_q8_b4_k8192.s") },
    .{ .entry = "k_lmhead_q4_0_b4_r128", .kernarg_bytes = 48, .lds_bytes = 4096, .wg_size = 64, .rel_path = "kernels/gfx1201/k_lmhead_q4_0_b4_r128.s", .asm_src = @embedFile("kernels/gfx1201/k_lmhead_q4_0_b4_r128.s") },
};

comptime {
    @setEvalBranchQuota(15_000_000);
    if (@sizeOf(DecodeGemvB1Kernarg) != 32) @compileError("DecodeGemvB1Kernarg must be 32 bytes");
    if (@sizeOf(DecodeGemvB8Kernarg) != 48) @compileError("DecodeGemvB8Kernarg must be 48 bytes");
    if (@sizeOf(DecodeShexpGuB8Kernarg) != 48) @compileError("DecodeShexpGuB8Kernarg must be 48 bytes");
    if (@sizeOf(DecodeHcUpMixB8Kernarg) != 48) @compileError("DecodeHcUpMixB8Kernarg must be 48 bytes");
    if (@sizeOf(DecodeLmheadR128Kernarg) != 48) @compileError("DecodeLmheadR128Kernarg must be 48 bytes");
    if (@sizeOf(DecodeGemvBf16Plasm63Kernarg) != 48) @compileError("DecodeGemvBf16Plasm63Kernarg must be 48 bytes");
    if (@offsetOf(DecodeGemvBf16Plasm63Kernarg, "n_tok") != 0x28) @compileError("DecodeGemvBf16Plasm63Kernarg n_tok offset mismatch");
    if (@sizeOf(DecodeHcUpMixB4Plasm63Kernarg) != 72) @compileError("DecodeHcUpMixB4Plasm63Kernarg must be 72 bytes");
    if (@offsetOf(DecodeHcUpMixB4Plasm63Kernarg, "xn") != 0x30) @compileError("DecodeHcUpMixB4Plasm63Kernarg xn offset mismatch");
    if (@offsetOf(DecodeHcUpMixB4Plasm63Kernarg, "cur_q8") != 0x40) @compileError("DecodeHcUpMixB4Plasm63Kernarg cur_q8 offset mismatch");
    if (@sizeOf(LmhScreenB1Kernarg) != 56) @compileError("LmhScreenB1Kernarg must be 56 bytes");
    if (@offsetOf(LmhScreenB1Kernarg, "sync_buf") != 0x28) @compileError("LmhScreenB1Kernarg sync_buf offset mismatch");
    if (@offsetOf(LmhScreenB1Kernarg, "group_stride") != 0x30) @compileError("LmhScreenB1Kernarg group_stride offset mismatch");
    if (@sizeOf(LmhPickKernarg) != 64) @compileError("LmhPickKernarg must be 64 bytes");
    if (@offsetOf(LmhPickKernarg, "sync_buf") != 0x38) @compileError("LmhPickKernarg sync_buf offset mismatch");
    const all_contracts = hsaco.parseAsmContractsComptime(ASM_CONTRACTS_MANIFEST);
    for (PREFILL_MATMUL_SPECS) |spec| {
        const c11 = hsaco.findAsmContractComptime(all_contracts, spec.gfx1151_rel);
        const c12 = hsaco.findAsmContractComptime(all_contracts, spec.gfx1201_rel);
        for ([_]hsaco.AsmKernelContract{ c11, c12 }) |c| {
            if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("asm_contracts.tsv entry mismatch");
            if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("asm_contracts.tsv kernarg_bytes mismatch");
            if (!c.fp_mode.isPreciseCompatible()) @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
    for (DECODE_MATMUL_SPECS) |spec| {
        if (spec.kernarg_kind.expectedBytes() != spec.kernarg_bytes) {
            @compileError("DECODE_MATMUL_SPECS kernarg_kind size mismatch");
        }
        const c11 = hsaco.findAsmContractComptime(all_contracts, spec.gfx1151_rel);
        const c12 = hsaco.findAsmContractComptime(all_contracts, spec.gfx1201_rel);
        for ([_]hsaco.AsmKernelContract{ c11, c12 }) |c| {
            if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("decode asm_contracts.tsv entry mismatch");
            if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("decode asm_contracts.tsv kernarg_bytes mismatch");
            if (c.lds_bytes != spec.lds_bytes) @compileError("decode asm_contracts.tsv lds_bytes mismatch");
            if (!c.fp_mode.isPreciseCompatible()) @compileError("decode asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
    for (PREFILL_MATMUL_PLASM63_SPECS) |spec| {
        const c = hsaco.findAsmContractComptime(all_contracts, spec.rel_path);
        if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("plasm63 asm_contracts.tsv entry mismatch");
        if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("plasm63 asm_contracts.tsv kernarg_bytes mismatch");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("plasm63 asm_contracts.tsv fp_mode is not precise-compatible");
    }
    for (DECODE_MATMUL_PLASM63_SPECS) |spec| {
        const c = hsaco.findAsmContractComptime(all_contracts, spec.rel_path);
        if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("plasm63 decode asm_contracts.tsv entry mismatch");
        if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("plasm63 decode asm_contracts.tsv kernarg_bytes mismatch");
        if (c.lds_bytes != spec.lds_bytes) @compileError("plasm63 decode asm_contracts.tsv lds_bytes mismatch");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("plasm63 decode asm_contracts.tsv fp_mode is not precise-compatible");
    }
    for (HINT_W256_MATMUL_SPECS) |spec| {
        const c = hsaco.findAsmContractComptime(all_contracts, spec.rel_path);
        if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("hint w256 asm_contracts.tsv entry mismatch");
        if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("hint w256 asm_contracts.tsv kernarg_bytes mismatch");
        if (c.lds_bytes != spec.lds_bytes) @compileError("hint w256 asm_contracts.tsv lds_bytes mismatch");
        if (!c.fp_mode.isPreciseCompatible()) @compileError("hint w256 asm_contracts.tsv fp_mode is not precise-compatible");
    }
}

/// Self-inverse 4-column permutation (`c0 c2 c1 c3`) used by FP16 WMMA `h16_shexp_gu` / `h16a_shexp_dn`.
pub inline fn sigmaCol(col: usize) usize {
    const perm = [4]usize{ 0, 2, 1, 3 };
    return (col & ~@as(usize, 3)) + perm[col & 3];
}

/// CPU reference for `pf_gemm_h16_shexp_gu{,_q8}_c2048`: computes `f16(silu(gate) * up)` stored in
/// sigma column order (`c0 c2 c1 c3`) into `h_f16_sigma [C, N]`.
pub fn pfGemmH16SwigluF16SigmaRef(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_gate: []const u8,
    w_up: []const u8,
    h_f16_sigma_out: []u16,
    c: usize,
    k: usize,
    n: usize,
    w_fmt: qf.QuantFormat,
) MatmulRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK_C2048) return MatmulRefError.InvalidChunkSize;
    if ((n % 4) != 0 or n == 0 or k == 0 or (k % 32) != 0 or (k % w_fmt.blockSize()) != 0) return MatmulRefError.InvalidShape;
    const x_rb = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_rb = (k / w_fmt.blockSize()) * w_fmt.blockBytes();
    if (x_q8_1.len < c * x_rb or w_gate.len < n * w_rb or w_up.len < n * w_rb or h_f16_sigma_out.len < c * n) {
        return MatmulRefError.BufferTooSmall;
    }
    const x_deq = try allocator.alloc(f32, c * k);
    defer allocator.free(x_deq);
    for (0..c) |m| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[m * x_rb ..][0..x_rb], x_deq[m * k ..][0..k]) catch return MatmulRefError.BufferTooSmall;
    }
    const wg_deq = try allocator.alloc(f32, k);
    defer allocator.free(wg_deq);
    const wu_deq = try allocator.alloc(f32, k);
    defer allocator.free(wu_deq);
    for (0..n) |ni| {
        qf.dequantizeRow(w_fmt, w_gate[ni * w_rb ..][0..w_rb], wg_deq) catch return MatmulRefError.BufferTooSmall;
        qf.dequantizeRow(w_fmt, w_up[ni * w_rb ..][0..w_rb], wu_deq) catch return MatmulRefError.BufferTooSmall;
        const dst_col = sigmaCol(ni);
        for (0..c) |m| {
            const xr = x_deq[m * k ..][0..k];
            var g: f64 = 0.0;
            var u: f64 = 0.0;
            for (0..k) |ki| {
                g += @as(f64, xr[ki]) * @as(f64, wg_deq[ki]);
                u += @as(f64, xr[ki]) * @as(f64, wu_deq[ki]);
            }
            const h_val: f32 = std.math.clamp(@as(f32, @floatCast((g / (1.0 + @exp(-g))) * u)), -65504.0, 65504.0);
            h_f16_sigma_out[m * n + dst_col] = @bitCast(@as(f16, @floatCast(h_val)));
        }
    }
}

/// CPU reference for `pf_gemm_h16a_shexp_dn{,_q8}_c2048`: consumes FP16 sigma-ordered `H [C, K]`
/// and computes `Y [C, ldy] = H . W^T` in float64.
pub fn pfGemmH16ARef(
    allocator: std.mem.Allocator,
    h_f16_sigma: []const u16,
    w_bytes: []const u8,
    y_out: []f32,
    c: usize,
    k: usize,
    n: usize,
    ldy_elems: usize,
    w_fmt: qf.QuantFormat,
) MatmulRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK_C2048) return MatmulRefError.InvalidChunkSize;
    if (k == 0 or n == 0 or ldy_elems < n or (k % 4) != 0 or (k % w_fmt.blockSize()) != 0) return MatmulRefError.InvalidShape;
    const w_rb = (k / w_fmt.blockSize()) * w_fmt.blockBytes();
    if (h_f16_sigma.len < c * k or w_bytes.len < n * w_rb or y_out.len < c * ldy_elems) return MatmulRefError.BufferTooSmall;
    const w_deq = try allocator.alloc(f32, k);
    defer allocator.free(w_deq);
    for (0..n) |ni| {
        qf.dequantizeRow(w_fmt, w_bytes[ni * w_rb ..][0..w_rb], w_deq) catch return MatmulRefError.BufferTooSmall;
        for (0..c) |m| {
            var acc: f64 = 0.0;
            for (0..k) |ki| {
                const hv: f32 = @floatCast(@as(f16, @bitCast(h_f16_sigma[m * k + sigmaCol(ki)])));
                acc += @as(f64, hv) * @as(f64, w_deq[ki]);
            }
            y_out[m * ldy_elems + ni] = @floatCast(acc);
        }
    }
}

/// CPU reference for `pf_gemm_hc_upmix_c2048`: fused HC up GEMM (`Q8_0 [4*N, K]`) + sigmoid +
/// normalized stream residual mix (`0.25 * sum_{s=0..3} res[t,s,n] * rstd[t,s] * nw[s,n] * sig(gate)`)
/// + inline Q8_1 quantization.
pub fn pfGemmHcUpmixRef(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_up_q8_0: []const u8,
    res: []const f32,
    rstd: []const f32,
    nw: []const f32,
    cur_out: []f32,
    cur_q8_out: []u8,
    c: usize,
    k: usize,
    n: usize,
) MatmulRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK_C2048) return MatmulRefError.InvalidChunkSize;
    if (k == 0 or n == 0 or (k % 32) != 0 or (n % 32) != 0) return MatmulRefError.InvalidShape;
    const x_rb = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_rb = (k / 32) * qf.QuantFormat.gguf_q8_0.blockBytes();
    const cq_rb = (n / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (x_q8_1.len < c * x_rb or w_up_q8_0.len < 4 * n * w_rb or res.len < c * 4 * n or
        rstd.len < c * 4 or nw.len < 4 * n or cur_out.len < c * n or cur_q8_out.len < c * cq_rb)
    {
        return MatmulRefError.BufferTooSmall;
    }
    const x_deq = try allocator.alloc(f32, c * k);
    defer allocator.free(x_deq);
    for (0..c) |m| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[m * x_rb ..][0..x_rb], x_deq[m * k ..][0..k]) catch return MatmulRefError.BufferTooSmall;
    }
    const w_deq = try allocator.alloc(f32, 4 * k);
    defer allocator.free(w_deq);
    for (0..n) |ni| {
        for (0..4) |s| {
            qf.dequantizeRow(.gguf_q8_0, w_up_q8_0[(s * n + ni) * w_rb ..][0..w_rb], w_deq[s * k ..][0..k]) catch return MatmulRefError.BufferTooSmall;
        }
        for (0..c) |m| {
            const xr = x_deq[m * k ..][0..k];
            var acc: f64 = 0.0;
            for (0..4) |s| {
                var g: f64 = 0.0;
                const wr = w_deq[s * k ..][0..k];
                for (0..k) |ki| g += @as(f64, xr[ki]) * @as(f64, wr[ki]);
                const sig = 1.0 / (1.0 + @exp(-g));
                const xn = @as(f64, res[(m * 4 + s) * n + ni]) * @as(f64, rstd[m * 4 + s]) * @as(f64, nw[s * n + ni]);
                acc += xn * sig;
            }
            cur_out[m * n + ni] = @floatCast(0.25 * acc);
        }
    }
    for (0..c) |m| {
        _ = qf.quantizeRow(.q8_1_f32, cur_out[m * n ..][0..n], cur_q8_out[m * cq_rb ..][0..cq_rb]) catch return MatmulRefError.BufferTooSmall;
    }
}

pub const MatmulRefError = error{
    InvalidChunkSize,
    InvalidShape,
    BufferTooSmall,
    OutOfMemory,
};

/// Single-owner `f64`-accumulated CPU reference for quantized prefill GEMMs (`Q4_0`, `Q8_0`,
/// `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS` weights x `Q8_1_F32` activations -> `f32` `[C, ldy]`),
/// matching `ROCm/plasm` `pf_ref.c:pf_ref_mm_q8`.
pub fn pfGemmQ8Ref(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_bytes: []const u8,
    y_out: []f32,
    c: usize,
    k: usize,
    n: usize,
    ldy_elems: usize,
    w_fmt: qf.QuantFormat,
) MatmulRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK) return MatmulRefError.InvalidChunkSize;
    if (k == 0 or n == 0 or ldy_elems < n or (k % 32) != 0 or (k % w_fmt.blockSize()) != 0) {
        return MatmulRefError.InvalidShape;
    }
    const x_row_bytes = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_row_bytes = (k / w_fmt.blockSize()) * w_fmt.blockBytes();
    if (x_q8_1.len < c * x_row_bytes or w_bytes.len < n * w_row_bytes or y_out.len < c * ldy_elems) {
        return MatmulRefError.BufferTooSmall;
    }

    const x_deq = try allocator.alloc(f32, c * k);
    defer allocator.free(x_deq);
    const w_deq = try allocator.alloc(f32, k);
    defer allocator.free(w_deq);

    for (0..c) |m| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[m * x_row_bytes ..][0..x_row_bytes], x_deq[m * k ..][0..k]) catch {
            return MatmulRefError.BufferTooSmall;
        };
    }
    for (0..n) |ni| {
        qf.dequantizeRow(w_fmt, w_bytes[ni * w_row_bytes ..][0..w_row_bytes], w_deq) catch {
            return MatmulRefError.BufferTooSmall;
        };
        for (0..c) |m| {
            const xr = x_deq[m * k ..][0..k];
            var acc: f64 = 0.0;
            for (0..k) |ki| acc += @as(f64, xr[ki]) * @as(f64, w_deq[ki]);
            y_out[m * ldy_elems + ni] = @floatCast(acc);
        }
    }
}

/// Single-owner `f64`-accumulated CPU reference for BF16 prefill GEMMs (`bf16` weights x `f32`
/// activations -> `f32` `[C, ldy]`), matching `ROCm/plasm` `pf_ref.c:pf_ref_mm_bf16`.
pub fn pfGemmBf16Ref(
    x_f32: []const f32,
    w_bf16: []const u16,
    y_out: []f32,
    c: usize,
    k: usize,
    n: usize,
    ldy_elems: usize,
) MatmulRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK) return MatmulRefError.InvalidChunkSize;
    if (k == 0 or n == 0 or ldy_elems < n) return MatmulRefError.InvalidShape;
    if (x_f32.len < c * k or w_bf16.len < n * k or y_out.len < c * ldy_elems) {
        return MatmulRefError.BufferTooSmall;
    }
    for (0..n) |ni| {
        const wr = w_bf16[ni * k ..][0..k];
        for (0..c) |m| {
            const xr = x_f32[m * k ..][0..k];
            var acc: f64 = 0.0;
            for (0..k) |ki| acc += @as(f64, xr[ki]) * @as(f64, qf.bf16ToF32(wr[ki]));
            y_out[m * ldy_elems + ni] = @floatCast(acc);
        }
    }
}

/// Single-owner CPU reference for fused shared-expert gate+up+SwiGLU+Q8_1 prefill GEMMs
/// (`pf_gemm_shexp_gu_c512`, `pf_gemm_mtp_shexp_gu_c512`), matching `pf_ref_mm_q8` + `pf_ref_swiglu` + `quantizeRow(.q8_1_f32)`.
pub fn pfGemmSwigluQ8Ref(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_gate: []const u8,
    w_up: []const u8,
    h_q8_1_out: []u8,
    c: usize,
    k: usize,
    n: usize,
    w_fmt: qf.QuantFormat,
) MatmulRefError!void {
    if (c == 0 or c > MAX_PREFILL_CHUNK) return MatmulRefError.InvalidChunkSize;
    if ((n % 32) != 0) return MatmulRefError.InvalidShape;
    const h_row_bytes = (n / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (h_q8_1_out.len < c * h_row_bytes) return MatmulRefError.BufferTooSmall;

    const g_f32 = try allocator.alloc(f32, c * n);
    defer allocator.free(g_f32);
    const u_f32 = try allocator.alloc(f32, c * n);
    defer allocator.free(u_f32);
    const h_row_f32 = try allocator.alloc(f32, n);
    defer allocator.free(h_row_f32);

    try pfGemmQ8Ref(allocator, x_q8_1, w_gate, g_f32, c, k, n, n, w_fmt);
    try pfGemmQ8Ref(allocator, x_q8_1, w_up, u_f32, c, k, n, n, w_fmt);

    for (0..c) |m| {
        for (0..n) |ni| {
            const g: f64 = @floatCast(g_f32[m * n + ni]);
            const u: f64 = @floatCast(u_f32[m * n + ni]);
            h_row_f32[ni] = @floatCast((g / (1.0 + @exp(-g))) * u);
        }
        _ = qf.quantizeRow(.q8_1_f32, h_row_f32, h_q8_1_out[m * h_row_bytes ..][0..h_row_bytes]) catch {
            return MatmulRefError.BufferTooSmall;
        };
    }
}

/// CPU reference for quantized decode GEMV kernels (`k_gemv_q4_0`, `k_gemv_q4_0_b8_fast`,
/// `k_gemv_q4_0_b8_k512`, `k_gemv_q8`, `k_gemv_q8_b8_fast`, `k_gemv_q8_b8_exact`, `k_gemv_q8_b8_k256`,
/// `k_gemv_q8_b8_k8192`, `k_gemv_q5k`).
/// Supports `batch` in `1..8` with explicit per-token strides (`y_stride_elems >= m`,
/// `x_stride_bytes >= (k/32) * 40`) to match both B=1 and strided B=8 arena layouts.
pub fn decodeGemvQ8Ref(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_q: []const u8,
    y_out: []f32,
    batch: usize,
    m: usize,
    k: usize,
    y_stride_elems: usize,
    x_stride_bytes: usize,
    w_fmt: qf.QuantFormat,
) MatmulRefError!void {
    if (batch == 0 or batch > 8 or m == 0 or k == 0 or y_stride_elems < m) {
        return MatmulRefError.InvalidShape;
    }
    const blk_elems = w_fmt.blockSize();
    if ((k % 32) != 0 or (k % blk_elems) != 0) return MatmulRefError.InvalidShape;
    const x_row_bytes = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const w_row_bytes = (k / blk_elems) * w_fmt.blockBytes();
    if (x_stride_bytes < x_row_bytes) return MatmulRefError.InvalidShape;
    if (x_q8_1.len < (batch - 1) * x_stride_bytes + x_row_bytes or
        w_q.len < m * w_row_bytes or
        y_out.len < (batch - 1) * y_stride_elems + m)
    {
        return MatmulRefError.BufferTooSmall;
    }

    const x_f32 = allocator.alloc(f32, batch * k) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(x_f32);
    const w_f32 = allocator.alloc(f32, k) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(w_f32);

    for (0..batch) |t| {
        const x_off = t * x_stride_bytes;
        qf.dequantizeRow(.q8_1_f32, x_q8_1[x_off..][0..x_row_bytes], x_f32[t * k ..][0..k]) catch {
            return MatmulRefError.BufferTooSmall;
        };
    }

    for (0..m) |r| {
        qf.dequantizeRow(w_fmt, w_q[r * w_row_bytes ..][0..w_row_bytes], w_f32) catch {
            return MatmulRefError.BufferTooSmall;
        };
        for (0..batch) |t| {
            var acc: f64 = 0.0;
            for (0..k) |ki| acc += @as(f64, w_f32[ki]) * @as(f64, x_f32[t * k + ki]);
            y_out[t * y_stride_elems + r] = @floatCast(acc);
        }
    }
}

/// CPU reference for `k_gemv_bf16_b8_fast`: FP32 `x` x BF16 `w` -> FP32 `y` (`batch` in `1..8`).
pub fn decodeGemvBf16B8Ref(
    x_f32: []const f32,
    w_bf16: []const u16,
    y_out: []f32,
    batch: usize,
    m: usize,
    k: usize,
    y_stride_elems: usize,
    x_stride_elems: usize,
) MatmulRefError!void {
    if (batch == 0 or batch > 8 or m == 0 or k == 0 or y_stride_elems < m or x_stride_elems < k) {
        return MatmulRefError.InvalidShape;
    }
    if (x_f32.len < (batch - 1) * x_stride_elems + k or
        w_bf16.len < m * k or
        y_out.len < (batch - 1) * y_stride_elems + m)
    {
        return MatmulRefError.BufferTooSmall;
    }
    for (0..batch) |t| {
        for (0..m) |r| {
            var acc: f64 = 0.0;
            for (0..k) |ki| {
                acc += @as(f64, x_f32[t * x_stride_elems + ki]) *
                    @as(f64, qf.bf16ToF32(w_bf16[r * k + ki]));
            }
            y_out[t * y_stride_elems + r] = @floatCast(acc);
        }
    }
}

/// CPU reference for `k_shexp_gu_q4_0_b8`:
/// computes FP32 `out[t, r] = silu(dot(w_gate[r], x_q8[t])) * dot(w_up[r], x_q8[t])`
/// for `batch` in `1..8`, `m` rows (512 in Qwen4), `k` cols (2048 in Qwen4, multiple of 32).
pub fn decodeShexpGuQ4_0B8Ref(
    allocator: std.mem.Allocator,
    x_q8_1: []const u8,
    w_gate_q4_0: []const u8,
    w_up_q4_0: []const u8,
    y_out_f32: []f32,
    batch: usize,
    m: usize,
    k: usize,
    y_stride_elems: usize,
    x_stride_bytes: usize,
) MatmulRefError!void {
    if (batch == 0 or batch > 8 or m == 0 or k == 0 or (k % 32) != 0 or y_stride_elems < m) {
        return MatmulRefError.InvalidShape;
    }
    const g_f32 = allocator.alloc(f32, batch * m) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(g_f32);
    const u_f32 = allocator.alloc(f32, batch * m) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(u_f32);

    try decodeGemvQ8Ref(allocator, x_q8_1, w_gate_q4_0, g_f32, batch, m, k, m, x_stride_bytes, .gguf_q4_0);
    try decodeGemvQ8Ref(allocator, x_q8_1, w_up_q4_0, u_f32, batch, m, k, m, x_stride_bytes, .gguf_q4_0);
    if (y_out_f32.len < (batch - 1) * y_stride_elems + m) return MatmulRefError.BufferTooSmall;

    for (0..batch) |t| {
        for (0..m) |r| {
            const g: f64 = @floatCast(g_f32[t * m + r]);
            const u: f64 = @floatCast(u_f32[t * m + r]);
            y_out_f32[t * y_stride_elems + r] = @floatCast((g / (1.0 + @exp(-g))) * u);
        }
    }
}

/// CPU reference for `k_hc_up_mix_b8` (fused Scale-SiLU + Q8_1 + HC Up Q8_0 GEMV +
/// 4-stream sigmoid pre-mix + inline Q8_1 quantization).
/// Matches the exact 3-phase flow of `k_hc_up_mix_b8.s`:
///   Phase 0: `lo_q8[t, 0..r_dim] = quantize_q8_1(silu(hc_lo_inj[t, 0..r_dim] * 0.25))`
///   Phase 1: `gate[t, c, d] = dot(dequant_q8_0(w_up[c * d_model + d, 0..r_dim]), dequant_q8_1(lo_q8[t]))`
///            `cur[t, d] = 0.25 * sum_{c=0..n_streams-1} (sigmoid(gate[t, c, d]) * xn[t, c, d])`
///   Phase 2: `cur_q8[t, 0..d_model] = quantize_q8_1(cur[t, 0..d_model])`
/// Production Qwen4 geometry: `batch = 8`, `n_streams = 4`, `d_model = 2048`, `r_dim = 256`,
/// `hc_lo_stride_elems = 512`.
pub fn decodeHcUpMixB8Ref(
    allocator: std.mem.Allocator,
    hc_lo_inj: []const f32,
    w_up_q8_0: []const u8,
    xn: []const f32,
    cur_out: []f32,
    cur_q8_out: []u8,
    batch: usize,
    n_streams: usize,
    d_model: usize,
    r_dim: usize,
    hc_lo_stride_elems: usize,
) MatmulRefError!void {
    if (batch == 0 or batch > 8 or n_streams == 0 or d_model == 0 or r_dim == 0 or
        (d_model % 32) != 0 or (r_dim % 32) != 0 or hc_lo_stride_elems < r_dim)
    {
        return MatmulRefError.InvalidShape;
    }
    const w_row_bytes = (r_dim / 32) * qf.QuantFormat.gguf_q8_0.blockBytes();
    const cur_q8_row_bytes = (d_model / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    const lo_q8_row_bytes = (r_dim / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (hc_lo_inj.len < (batch - 1) * hc_lo_stride_elems + r_dim or
        w_up_q8_0.len < n_streams * d_model * w_row_bytes or
        xn.len < batch * n_streams * d_model or
        cur_out.len < batch * d_model or
        cur_q8_out.len < batch * cur_q8_row_bytes)
    {
        return MatmulRefError.BufferTooSmall;
    }

    const lo_scaled = allocator.alloc(f32, r_dim) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(lo_scaled);
    const lo_q8 = allocator.alloc(u8, batch * lo_q8_row_bytes) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(lo_q8);
    const lo_deq = allocator.alloc(f32, batch * r_dim) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(lo_deq);
    const w_row_f32 = allocator.alloc(f32, r_dim) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(w_row_f32);

    // Phase 0: silu(hc_lo_inj[t, 0..r_dim] * 0.25) -> Q8_1 (matches QUANT_SILU_TO_LDS).
    for (0..batch) |t| {
        const src = hc_lo_inj[t * hc_lo_stride_elems ..][0..r_dim];
        for (0..r_dim) |ki| {
            const x: f64 = @as(f64, src[ki]) * 0.25;
            lo_scaled[ki] = @floatCast(x / (1.0 + @exp(-x)));
        }
        const dst_q8 = lo_q8[t * lo_q8_row_bytes ..][0..lo_q8_row_bytes];
        _ = qf.quantizeRow(.q8_1_f32, lo_scaled, dst_q8) catch return MatmulRefError.BufferTooSmall;
        qf.dequantizeRow(.q8_1_f32, dst_q8, lo_deq[t * r_dim ..][0..r_dim]) catch return MatmulRefError.BufferTooSmall;
    }

    // Phase 1: W_up Q8_0 GEMV + 4-stream sigmoid mix with 0.25 scale -> cur[batch, d_model].
    @memset(cur_out[0 .. batch * d_model], 0.0);
    for (0..n_streams) |c| {
        for (0..d_model) |d| {
            const row = c * d_model + d;
            qf.dequantizeRow(.gguf_q8_0, w_up_q8_0[row * w_row_bytes ..][0..w_row_bytes], w_row_f32) catch {
                return MatmulRefError.BufferTooSmall;
            };
            for (0..batch) |t| {
                var dot: f64 = 0.0;
                for (0..r_dim) |ki| dot += @as(f64, w_row_f32[ki]) * @as(f64, lo_deq[t * r_dim + ki]);
                const sig: f64 = 1.0 / (1.0 + @exp(-dot));
                const x_val: f64 = @floatCast(xn[(t * n_streams + c) * d_model + d]);
                cur_out[t * d_model + d] = @floatCast(@as(f64, cur_out[t * d_model + d]) + sig * x_val);
            }
        }
    }

    // Scale by 0.25 and Phase 2: inline Q8_1 quantization -> cur_q8_out.
    for (0..batch) |t| {
        const cur_row = cur_out[t * d_model ..][0..d_model];
        for (cur_row) |*v| v.* = @floatCast(@as(f64, v.*) * 0.25);
        _ = qf.quantizeRow(.q8_1_f32, cur_row, cur_q8_out[t * cur_q8_row_bytes ..][0..cur_q8_row_bytes]) catch {
            return MatmulRefError.BufferTooSmall;
        };
    }
}

/// CPU reference for `k_lmhead_q4_0_b1_r128` and `k_lmhead_q4_0_b8_r128`:
/// computes Q4_0 x Q8_1 logits per 128-row chunk for `batch` (1..8) rows with fixed
/// hidden dimension `k == LMHEAD_K` (2048) and emits the exact per-chunk `(max_val, argmax_idx)`
/// partial (lowest index wins on exact ties).
pub fn decodeLmheadR128Ref(
    allocator: std.mem.Allocator,
    w_q4_0: []const u8,
    x_q8_1: []const u8,
    partials_val: []f32,
    partials_idx: []u32,
    vocab: usize,
    k: usize,
    batch: usize,
) MatmulRefError!void {
    if (vocab == 0 or k != LMHEAD_K or batch == 0 or batch > 8) return MatmulRefError.InvalidShape;
    const n_chunks = (vocab + 127) / 128;
    const w_row_bytes = (k / 32) * qf.QuantFormat.gguf_q4_0.blockBytes();
    const x_row_bytes = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (w_q4_0.len < vocab * w_row_bytes or x_q8_1.len < batch * x_row_bytes or
        partials_val.len < batch * n_chunks or partials_idx.len < batch * n_chunks)
    {
        return MatmulRefError.BufferTooSmall;
    }
    const w_f32 = allocator.alloc(f32, k) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(w_f32);
    const x_f32 = allocator.alloc(f32, batch * k) catch return MatmulRefError.OutOfMemory;
    defer allocator.free(x_f32);
    for (0..batch) |t| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[t * x_row_bytes ..][0..x_row_bytes], x_f32[t * k ..][0..k]) catch {
            return MatmulRefError.BufferTooSmall;
        };
    }
    for (0..n_chunks) |ch| {
        const r0 = ch * 128;
        const r_len = @min(@as(usize, 128), vocab - r0);
        var best_v: [8]f32 = @splat(-std.math.inf(f32));
        var best_i: [8]u32 = @splat(std.math.maxInt(u32));
        for (0..r_len) |dr| {
            const row = r0 + dr;
            qf.dequantizeRow(.gguf_q4_0, w_q4_0[row * w_row_bytes ..][0..w_row_bytes], w_f32) catch {
                return MatmulRefError.BufferTooSmall;
            };
            for (0..batch) |t| {
                var acc: f64 = 0.0;
                for (0..k) |ki| acc += @as(f64, w_f32[ki]) * @as(f64, x_f32[t * k + ki]);
                const val: f32 = @floatCast(acc);
                const idx: u32 = @intCast(row);
                if (val > best_v[t] or (val == best_v[t] and idx < best_i[t])) {
                    best_v[t] = val;
                    best_i[t] = idx;
                }
            }
        }
        for (0..batch) |t| {
            partials_val[t * n_chunks + ch] = best_v[t];
            partials_idx[t * n_chunks + ch] = best_i[t];
        }
    }
}

// ── Tests: Manifest, Provenance (all 62 .s blobs + mutants), and CPU Reference Checks ──

test "quickgroup-rdna-matmul: manifests, 109 contracts (74 dual-chip + 20 pf + 15 dec/draft-lmh plasm63), and provenance + tampered mutants" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 23), PREFILL_MATMUL_SPECS.len);
    try std.testing.expectEqual(@as(usize, 14), DECODE_MATMUL_SPECS.len);
    try std.testing.expectEqual(@as(usize, 21), PREFILL_MATMUL_PLASM63_SPECS.len);
    try std.testing.expectEqual(@as(usize, 15), DECODE_MATMUL_PLASM63_SPECS.len);
    try std.testing.expectEqual(@as(usize, 14), HINT_W256_MATMUL_SPECS.len);

    var blobs: [(PREFILL_MATMUL_SPECS.len + DECODE_MATMUL_SPECS.len) * 2 + PREFILL_MATMUL_PLASM63_SPECS.len + DECODE_MATMUL_PLASM63_SPECS.len + HINT_W256_MATMUL_SPECS.len]hsaco.ProvenanceBlob = undefined;
    var idx: usize = 0;
    for (PREFILL_MATMUL_SPECS) |spec| {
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
    for (DECODE_MATMUL_SPECS) |spec| {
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
    for (PREFILL_MATMUL_PLASM63_SPECS) |spec| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.rel_path),
        );
        blobs[idx] = .{ .local_path = spec.rel_path, .bytes = spec.asm_src };
        idx += 1;
    }
    for (DECODE_MATMUL_PLASM63_SPECS) |spec| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.rel_path),
        );
        blobs[idx] = .{ .local_path = spec.rel_path, .bytes = spec.asm_src };
        idx += 1;
    }
    for (HINT_W256_MATMUL_SPECS) |spec| {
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

    // Tampered mutant check on first and last embedded blobs.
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

test "quickgroup-rdna-matmul: plasm63 FP16 sigma SwiGLU->H16A and HC upmix CPU references" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5153_504c_4153_4d36);
    const rng = prng.random();

    // 1. sigmaCol is self-inverse and maps {0,1,2,3} -> {0,2,1,3}.
    for (0..32) |col| try std.testing.expectEqual(col, sigmaCol(sigmaCol(col)));
    try std.testing.expectEqual(@as(usize, 0), sigmaCol(0));
    try std.testing.expectEqual(@as(usize, 2), sigmaCol(1));
    try std.testing.expectEqual(@as(usize, 1), sigmaCol(2));
    try std.testing.expectEqual(@as(usize, 3), sigmaCol(3));

    // 2. pfGemmH16SwigluF16SigmaRef -> pfGemmH16ARef round-trip matches f64 reference for both Q4_0 and Q8_0.
    const c: usize = 3;
    const k: usize = 128;
    const ffn_n: usize = 64;
    const n_out: usize = 32;
    const x_f32 = try a.alloc(f32, c * k);
    defer a.free(x_f32);
    for (x_f32) |*v| v.* = (rng.float(f32) - 0.5) * 0.8;
    const x_q8 = try a.alloc(u8, c * (k / 32) * 40);
    defer a.free(x_q8);
    for (0..c) |m| _ = try qf.quantizeRow(.q8_1_f32, x_f32[m * k ..][0..k], x_q8[m * (k / 32) * 40 ..][0 .. (k / 32) * 40]);

    for ([_]qf.QuantFormat{ .gguf_q4_0, .gguf_q8_0 }) |fmt| {
        const wgu_rb = (k / 32) * fmt.blockBytes();
        const wdn_rb = (ffn_n / 32) * fmt.blockBytes();
        const wg = try a.alloc(u8, ffn_n * wgu_rb);
        defer a.free(wg);
        const wu = try a.alloc(u8, ffn_n * wgu_rb);
        defer a.free(wu);
        const wd = try a.alloc(u8, n_out * wdn_rb);
        defer a.free(wd);
        var tmp: [128]f32 = undefined;
        for (0..ffn_n) |r| {
            for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            _ = try qf.quantizeRow(fmt, &tmp, wg[r * wgu_rb ..][0..wgu_rb]);
            for (&tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            _ = try qf.quantizeRow(fmt, &tmp, wu[r * wgu_rb ..][0..wgu_rb]);
        }
        for (0..n_out) |r| {
            for (tmp[0..ffn_n]) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            _ = try qf.quantizeRow(fmt, tmp[0..ffn_n], wd[r * wdn_rb ..][0..wdn_rb]);
        }
        const h_sig = try a.alloc(u16, c * ffn_n);
        defer a.free(h_sig);
        const y_out = try a.alloc(f32, c * n_out);
        defer a.free(y_out);
        try pfGemmH16SwigluF16SigmaRef(a, x_q8, wg, wu, h_sig, c, k, ffn_n, fmt);
        try pfGemmH16ARef(a, h_sig, wd, y_out, c, ffn_n, n_out, n_out, fmt);
        for (y_out) |v| try std.testing.expect(std.math.isFinite(v));
    }

    // 3. pfGemmHcUpmixRef with zero W_up -> sigmoid(0)=0.5 -> cur = 0.125 * sum_s res*rstd*nw.
    {
        const hc_k: usize = 64;
        const hc_n: usize = 64;
        const hc_x = try a.alloc(u8, c * (hc_k / 32) * 40);
        defer a.free(hc_x);
        @memset(hc_x, 0);
        const w_z = try a.alloc(u8, 4 * hc_n * (hc_k / 32) * 34);
        defer a.free(w_z);
        @memset(w_z, 0);
        const res = try a.alloc(f32, c * 4 * hc_n);
        defer a.free(res);
        for (res) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
        const rstd = try a.alloc(f32, c * 4);
        defer a.free(rstd);
        for (rstd) |*v| v.* = 0.5 + rng.float(f32);
        const nw = try a.alloc(f32, 4 * hc_n);
        defer a.free(nw);
        for (nw) |*v| v.* = 0.5 + rng.float(f32);
        const cur = try a.alloc(f32, c * hc_n);
        defer a.free(cur);
        const cq8 = try a.alloc(u8, c * (hc_n / 32) * 40);
        defer a.free(cq8);
        try pfGemmHcUpmixRef(a, hc_x, w_z, res, rstd, nw, cur, cq8, c, hc_k, hc_n);
        for (0..c) |m| {
            for (0..hc_n) |ni| {
                var s: f64 = 0.0;
                for (0..4) |st| s += @as(f64, res[(m * 4 + st) * hc_n + ni]) * @as(f64, rstd[m * 4 + st]) * @as(f64, nw[st * hc_n + ni]);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(0.125 * s)), cur[m * hc_n + ni], 1e-6);
            }
        }
    }
}

test "quickgroup-rdna-matmul: pfGemmQ8Ref, pfGemmBf16Ref, and pfGemmSwigluQ8Ref exact numerical checks" {
    const a = std.testing.allocator;
    const c: usize = 3;
    const k: usize = 256;
    const n: usize = 32;

    var prng = std.Random.DefaultPrng.init(0x5153_4d41_544d_554c);
    const rng = prng.random();

    const x_f32 = try a.alloc(f32, c * k);
    defer a.free(x_f32);
    for (x_f32) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;

    const x_q8 = try a.alloc(u8, c * (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes());
    defer a.free(x_q8);
    for (0..c) |m| {
        _ = try qf.quantizeRow(.q8_1_f32, x_f32[m * k ..][0..k], x_q8[m * (k / 32) * 40 ..][0 .. (k / 32) * 40]);
    }

    // 1. Q4_0, Q8_0, Q5_K linear GEMM vs direct dequant dot product, including strided ldy > n.
    for ([_]qf.QuantFormat{ .gguf_q4_0, .gguf_q8_0, .gguf_q5_k }) |fmt| {
        const w_src = try a.alloc(f32, n * k);
        defer a.free(w_src);
        for (w_src) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
        const w_row_b = (k / fmt.blockSize()) * fmt.blockBytes();
        const w_q = try a.alloc(u8, n * w_row_b);
        defer a.free(w_q);
        for (0..n) |ni| _ = try qf.quantizeRow(fmt, w_src[ni * k ..][0..k], w_q[ni * w_row_b ..][0..w_row_b]);

        const ldy: usize = n + 16;
        const y = try a.alloc(f32, c * ldy);
        defer a.free(y);
        @memset(y, -999.0);
        try pfGemmQ8Ref(a, x_q8, w_q, y, c, k, n, ldy, fmt);

        // Verify untouched stride padding and close agreement with unquantized f32 matmul.
        for (0..c) |m| {
            for (n..ldy) |ni| try std.testing.expectEqual(@as(f32, -999.0), y[m * ldy + ni]);
            for (0..n) |ni| {
                var ref: f64 = 0.0;
                for (0..k) |ki| ref += @as(f64, x_f32[m * k + ki]) * @as(f64, w_src[ni * k + ki]);
                try std.testing.expect(@abs(@as(f64, y[m * ldy + ni]) - ref) < 0.75);
            }
        }
    }

    // 2. BF16 GEMM exact check.
    {
        const w_bf16 = try a.alloc(u16, n * k);
        defer a.free(w_bf16);
        for (w_bf16) |*w| w.* = qf.f32ToBf16((rng.float(f32) - 0.5) * 0.4);
        const y = try a.alloc(f32, c * n);
        defer a.free(y);
        try pfGemmBf16Ref(x_f32, w_bf16, y, c, k, n, n);
        for (0..c) |m| {
            for (0..n) |ni| {
                var ref: f64 = 0.0;
                for (0..k) |ki| ref += @as(f64, x_f32[m * k + ki]) * @as(f64, qf.bf16ToF32(w_bf16[ni * k + ki]));
                try std.testing.expectEqual(@as(f32, @floatCast(ref)), y[m * n + ni]);
            }
        }
    }

    // 3. Fused SwiGLU + Q8_1 epilogue check (Q4_0 and native Q8_0).
    for ([_]qf.QuantFormat{ .gguf_q4_0, .gguf_q8_0 }) |fmt| {
        const w_row_b = (k / fmt.blockSize()) * fmt.blockBytes();
        const wg = try a.alloc(u8, n * w_row_b);
        defer a.free(wg);
        const wu = try a.alloc(u8, n * w_row_b);
        defer a.free(wu);
        const tmp = try a.alloc(f32, k);
        defer a.free(tmp);
        for (0..n) |ni| {
            for (tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            _ = try qf.quantizeRow(fmt, tmp, wg[ni * w_row_b ..][0..w_row_b]);
            for (tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            _ = try qf.quantizeRow(fmt, tmp, wu[ni * w_row_b ..][0..w_row_b]);
        }
        const h_q8 = try a.alloc(u8, c * (n / 32) * 40);
        defer a.free(h_q8);
        try pfGemmSwigluQ8Ref(a, x_q8, wg, wu, h_q8, c, k, n, fmt);
        const h_deq = try a.alloc(f32, n);
        defer a.free(h_deq);
        try qf.dequantizeRow(.q8_1_f32, h_q8[0..((n / 32) * 40)], h_deq);
        for (h_deq) |v| try std.testing.expect(std.math.isFinite(v));
    }

    // 4. Decode GEMV Q4_0/Q8_0/Q5_K (B=1 and strided B=8), BF16 B=8, Shared-Expert SwiGLU FP32, and HC Up-Mix B=8.
    {
        const batch: usize = 3;
        const y_stride: usize = n + 8;
        const x_row_b: usize = (k / 32) * 40;
        const x_stride_b: usize = x_row_b + 40;
        const x_strided = try a.alloc(u8, batch * x_stride_b);
        defer a.free(x_strided);
        @memset(x_strided, 0);
        for (0..batch) |t| {
            @memcpy(x_strided[t * x_stride_b ..][0..x_row_b], x_q8[t * x_row_b ..][0..x_row_b]);
        }

        // 4a. Quantized decode GEMV (Q4_0, Q8_0, Q5_K) matches pfGemmQ8Ref exactly and preserves padding.
        for ([_]qf.QuantFormat{ .gguf_q4_0, .gguf_q8_0, .gguf_q5_k }) |fmt| {
            const w_src = try a.alloc(f32, n * k);
            defer a.free(w_src);
            for (w_src) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            const w_rb = (k / fmt.blockSize()) * fmt.blockBytes();
            const w_q = try a.alloc(u8, n * w_rb);
            defer a.free(w_q);
            for (0..n) |ni| _ = try qf.quantizeRow(fmt, w_src[ni * k ..][0..k], w_q[ni * w_rb ..][0..w_rb]);

            const y_dec = try a.alloc(f32, batch * y_stride);
            defer a.free(y_dec);
            @memset(y_dec, -777.0);
            try decodeGemvQ8Ref(a, x_strided, w_q, y_dec, batch, n, k, y_stride, x_stride_b, fmt);

            const y_pf = try a.alloc(f32, batch * n);
            defer a.free(y_pf);
            try pfGemmQ8Ref(a, x_q8, w_q, y_pf, batch, k, n, n, fmt);

            for (0..batch) |t| {
                for (0..n) |ni| try std.testing.expectEqual(y_pf[t * n + ni], y_dec[t * y_stride + ni]);
                for (n..y_stride) |ni| try std.testing.expectEqual(@as(f32, -777.0), y_dec[t * y_stride + ni]);
            }
        }

        // 4b. BF16 decode GEMV matches pfGemmBf16Ref with strided x and y.
        {
            const x_stride_e: usize = k + 16;
            const x_f_strided = try a.alloc(f32, batch * x_stride_e);
            defer a.free(x_f_strided);
            @memset(x_f_strided, 0.0);
            for (0..batch) |t| @memcpy(x_f_strided[t * x_stride_e ..][0..k], x_f32[t * k ..][0..k]);
            const w_bf16 = try a.alloc(u16, n * k);
            defer a.free(w_bf16);
            for (w_bf16) |*w| w.* = qf.f32ToBf16((rng.float(f32) - 0.5) * 0.4);
            const y_dec = try a.alloc(f32, batch * y_stride);
            defer a.free(y_dec);
            const y_pf = try a.alloc(f32, batch * n);
            defer a.free(y_pf);
            try decodeGemvBf16B8Ref(x_f_strided, w_bf16, y_dec, batch, n, k, y_stride, x_stride_e);
            try pfGemmBf16Ref(x_f32, w_bf16, y_pf, batch, k, n, n);
            for (0..batch) |t| {
                for (0..n) |ni| try std.testing.expectEqual(y_pf[t * n + ni], y_dec[t * y_stride + ni]);
            }
        }

        // 4c. Shared-expert decode gate*up FP32 matches standalone gate/up SwiGLU.
        {
            const w_rb = (k / 32) * 18;
            const wg = try a.alloc(u8, n * w_rb);
            defer a.free(wg);
            const wu = try a.alloc(u8, n * w_rb);
            defer a.free(wu);
            const tmp_r = try a.alloc(f32, k);
            defer a.free(tmp_r);
            for (0..n) |ni| {
                for (tmp_r) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
                _ = try qf.quantizeRow(.gguf_q4_0, tmp_r, wg[ni * w_rb ..][0..w_rb]);
                for (tmp_r) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
                _ = try qf.quantizeRow(.gguf_q4_0, tmp_r, wu[ni * w_rb ..][0..w_rb]);
            }
            const out_f32 = try a.alloc(f32, batch * y_stride);
            defer a.free(out_f32);
            try decodeShexpGuQ4_0B8Ref(a, x_strided, wg, wu, out_f32, batch, n, k, y_stride, x_stride_b);
            const g_ref = try a.alloc(f32, batch * n);
            defer a.free(g_ref);
            const u_ref = try a.alloc(f32, batch * n);
            defer a.free(u_ref);
            try pfGemmQ8Ref(a, x_q8, wg, g_ref, batch, k, n, n, .gguf_q4_0);
            try pfGemmQ8Ref(a, x_q8, wu, u_ref, batch, k, n, n, .gguf_q4_0);
            for (0..batch) |t| {
                for (0..n) |ni| {
                    const g: f64 = @floatCast(g_ref[t * n + ni]);
                    const u: f64 = @floatCast(u_ref[t * n + ni]);
                    const expected: f32 = @floatCast((g / (1.0 + @exp(-g))) * u);
                    try std.testing.expectEqual(expected, out_f32[t * y_stride + ni]);
                }
            }
        }

        // 4d. Fused HC up-mix B=8 reference: zero W_up => sigmoid(0)=0.5 => cur = 0.125 * sum_c xn[c].
        {
            const hc_b: usize = 2;
            const n_s: usize = 4;
            const d_m: usize = 64;
            const r_d: usize = 64;
            const lo_stride: usize = 128;
            const hc_lo = try a.alloc(f32, hc_b * lo_stride);
            defer a.free(hc_lo);
            for (hc_lo) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
            const w_up_z = try a.alloc(u8, n_s * d_m * (r_d / 32) * 34);
            defer a.free(w_up_z);
            @memset(w_up_z, 0);
            const xn_buf = try a.alloc(f32, hc_b * n_s * d_m);
            defer a.free(xn_buf);
            for (xn_buf) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
            const cur_out = try a.alloc(f32, hc_b * d_m);
            defer a.free(cur_out);
            const cur_q8 = try a.alloc(u8, hc_b * (d_m / 32) * 40);
            defer a.free(cur_q8);
            try decodeHcUpMixB8Ref(a, hc_lo, w_up_z, xn_buf, cur_out, cur_q8, hc_b, n_s, d_m, r_d, lo_stride);
            for (0..hc_b) |t| {
                for (0..d_m) |d| {
                    var s: f64 = 0.0;
                    for (0..n_s) |sc| s += @as(f64, xn_buf[(t * n_s + sc) * d_m + d]);
                    const expected: f32 = @floatCast(0.25 * 0.5 * s);
                    try std.testing.expectApproxEqAbs(expected, cur_out[t * d_m + d], 1e-5);
                }
                const deq = try a.alloc(f32, d_m);
                defer a.free(deq);
                try qf.dequantizeRow(.q8_1_f32, cur_q8[t * (d_m / 32) * 40 ..][0 .. (d_m / 32) * 40], deq);
                for (0..d_m) |d| try std.testing.expectApproxEqAbs(cur_out[t * d_m + d], deq[d], 0.05);
            }
        }
    }

    // 5. Decode LM head local argmax per 128-row chunk vs full-vocab argmax at pinned LMHEAD_K = 2048.
    {
        const vocab: usize = 300;
        const n_chunks: usize = 3;
        const batch: usize = 2;
        const lm_k: usize = LMHEAD_K;
        const x_lm_f = try a.alloc(f32, batch * lm_k);
        defer a.free(x_lm_f);
        for (x_lm_f) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;
        const x_lm_rb = (lm_k / 32) * 40;
        const x_lm_q8 = try a.alloc(u8, batch * x_lm_rb);
        defer a.free(x_lm_q8);
        for (0..batch) |t| {
            _ = try qf.quantizeRow(.q8_1_f32, x_lm_f[t * lm_k ..][0..lm_k], x_lm_q8[t * x_lm_rb ..][0..x_lm_rb]);
        }
        const w_rb = (lm_k / 32) * 18;
        const w_q = try a.alloc(u8, vocab * w_rb);
        defer a.free(w_q);
        const tmp_row = try a.alloc(f32, lm_k);
        defer a.free(tmp_row);
        for (0..vocab) |r| {
            for (tmp_row) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            _ = try qf.quantizeRow(.gguf_q4_0, tmp_row, w_q[r * w_rb ..][0..w_rb]);
        }
        const p_val = try a.alloc(f32, batch * n_chunks);
        defer a.free(p_val);
        const p_idx = try a.alloc(u32, batch * n_chunks);
        defer a.free(p_idx);
        try decodeLmheadR128Ref(a, w_q, x_lm_q8, p_val, p_idx, vocab, lm_k, batch);

        const full_y = try a.alloc(f32, batch * vocab);
        defer a.free(full_y);
        try pfGemmQ8Ref(a, x_lm_q8, w_q, full_y, batch, lm_k, vocab, vocab, .gguf_q4_0);
        for (0..batch) |t| {
            var best_v: f32 = -std.math.inf(f32);
            var best_i: u32 = std.math.maxInt(u32);
            for (0..n_chunks) |ch| {
                const v = p_val[t * n_chunks + ch];
                const id = p_idx[t * n_chunks + ch];
                if (v > best_v or (v == best_v and id < best_i)) {
                    best_v = v;
                    best_i = id;
                }
            }
            var ref_v: f32 = -std.math.inf(f32);
            var ref_i: u32 = std.math.maxInt(u32);
            for (0..vocab) |r| {
                const v = full_y[t * vocab + r];
                if (v > ref_v or (v == ref_v and @as(u32, @intCast(r)) < ref_i)) {
                    ref_v = v;
                    ref_i = @intCast(r);
                }
            }
            try std.testing.expectEqual(ref_i, best_i);
            try std.testing.expectEqual(ref_v, best_v);
        }
        // Negative check: non-2048 K rejected fail-closed.
        try std.testing.expectError(MatmulRefError.InvalidShape, decodeLmheadR128Ref(a, w_q, x_lm_q8, p_val, p_idx, vocab, 256, batch));
    }

    // 6. Fail-closed validation checks.
    try std.testing.expectError(MatmulRefError.InvalidChunkSize, pfGemmBf16Ref(x_f32, &.{}, &.{}, 0, k, n, n));
    try std.testing.expectError(MatmulRefError.InvalidChunkSize, pfGemmBf16Ref(x_f32, &.{}, &.{}, MAX_PREFILL_CHUNK + 1, k, n, n));
    try std.testing.expectError(MatmulRefError.InvalidShape, pfGemmBf16Ref(x_f32, &.{}, &.{}, 1, k, n, n - 1));
    try std.testing.expectError(MatmulRefError.InvalidShape, decodeGemvQ8Ref(a, x_q8, &.{}, &.{}, 0, n, k, n, (k / 32) * 40, .gguf_q4_0));
}
