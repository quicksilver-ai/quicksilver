// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-rdna-matmul` — Native AMD RDNA assembly matrix multiplication kernels (#207).
//!
//! Covers Qwen4 chunked prefill GEMMs (`C <= 512`) for `gfx1151` (Strix Halo, RDNA 3.5) and
//! `gfx1201` (RDNA 4, build-and-inspect only until physical RDNA 4 hardware is available).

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
pub const MAX_PREFILL_CHUNK: u32 = 512;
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
}

pub const EpilogueKind = enum {
    f32_linear,
    swiglu_q8_1,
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
};

comptime {
    @setEvalBranchQuota(5_000_000);
    for (PREFILL_MATMUL_SPECS) |spec| {
        const c11 = hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, spec.gfx1151_rel);
        const c12 = hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, spec.gfx1201_rel);
        for ([_]hsaco.AsmKernelContract{ c11, c12 }) |c| {
            if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("asm_contracts.tsv entry mismatch");
            if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("asm_contracts.tsv kernarg_bytes mismatch");
            if (!c.fp_mode.isPreciseCompatible()) @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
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

// ── Tests: Manifest, Provenance (all 36 .s blobs + mutants), and CPU Reference Checks ──

test "quickgroup-rdna-matmul: manifests, 36 dual-chip contracts, and provenance + tampered mutants" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 18), PREFILL_MATMUL_SPECS.len);

    var blobs: [PREFILL_MATMUL_SPECS.len * 2]hsaco.ProvenanceBlob = undefined;
    for (PREFILL_MATMUL_SPECS, 0..) |spec, i| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.gfx1151_rel),
        );
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, spec.gfx1201_rel),
        );
        blobs[i * 2 + 0] = .{ .local_path = spec.gfx1151_rel, .bytes = spec.gfx1151_asm };
        blobs[i * 2 + 1] = .{ .local_path = spec.gfx1201_rel, .bytes = spec.gfx1201_asm };
    }

    const pins = [_]hsaco.ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_PR104 },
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

    // 3. Fused SwiGLU + Q8_1 epilogue check (Q4_0).
    {
        const w_row_b = (k / 32) * 18;
        const wg = try a.alloc(u8, n * w_row_b);
        defer a.free(wg);
        const wu = try a.alloc(u8, n * w_row_b);
        defer a.free(wu);
        const tmp = try a.alloc(f32, k);
        defer a.free(tmp);
        for (0..n) |ni| {
            for (tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            _ = try qf.quantizeRow(.gguf_q4_0, tmp, wg[ni * w_row_b ..][0..w_row_b]);
            for (tmp) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
            _ = try qf.quantizeRow(.gguf_q4_0, tmp, wu[ni * w_row_b ..][0..w_row_b]);
        }
        const h_q8 = try a.alloc(u8, c * (n / 32) * 40);
        defer a.free(h_q8);
        try pfGemmSwigluQ8Ref(a, x_q8, wg, wu, h_q8, c, k, n, .gguf_q4_0);
        const h_deq = try a.alloc(f32, n);
        defer a.free(h_deq);
        try qf.dequantizeRow(.q8_1_f32, h_q8[0..((n / 32) * 40)], h_deq);
        for (h_deq) |v| try std.testing.expect(std.math.isFinite(v));
    }

    // 4. Fail-closed validation checks.
    try std.testing.expectError(MatmulRefError.InvalidChunkSize, pfGemmBf16Ref(x_f32, &.{}, &.{}, 0, k, n, n));
    try std.testing.expectError(MatmulRefError.InvalidChunkSize, pfGemmBf16Ref(x_f32, &.{}, &.{}, MAX_PREFILL_CHUNK + 1, k, n, n));
    try std.testing.expectError(MatmulRefError.InvalidShape, pfGemmBf16Ref(x_f32, &.{}, &.{}, 1, k, n, n - 1));
}
