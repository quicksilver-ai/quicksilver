// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-rdna-drafter` — Native AMD RDNA assembly DFlash-2 drafter kernels (#207).
//!
//! Covers Qwen4 DFlash-2 speculative drafter kernels (`gfx1151` Strix Halo RDNA 3.5 and
//! `gfx1201` RDNA 4, build-and-inspect only until physical RDNA 4 hardware is available):
//!   - `k_df_causal_gqa`: PR #104 2-mode Split-KV (S=8) + Combine + inline Q8_1 sliding-window GQA
//!   - `k_df_gemv_q4_0_b8`: 8-token Q4_0 x Q8_1 DP4A GEMV (`K % 512 == 0`)
//!   - `k_df_gemv_q8_b8`: 8-token Q8_0 x Q8_1 DP4A GEMV (`K % 512 == 0`)
//!   - `k_df_lmhead_q4_0_b7_topk16_r128`: 7-token Q4_0 LM head with fused per-128-row exact top-16
//!   - `k_df_topk16_s2_r128`: Stage-2 exact top-16 reduction across LM head chunks (`N <= 32768`)
//!   - `k_df_dyn_conv`: Dynamic 2-tap grouped conv + optional residual + optional inline Q8_1 (`D=2048`)
//!
//! Status: NOT VERIFIED ON HARDWARE (pending live Strix Halo HSA parity run).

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

pub const DF_Q8_WMMA_I8_GFX1151_REL: []const u8 = "kernels/gfx1151/k_df_q8_wmma_i8.s";
pub const DF_Q8_WMMA_I8_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_df_q8_wmma_i8.s");
pub const DF_Q8_WMMA_I8_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, DF_Q8_WMMA_I8_GFX1151_REL);

pub const DF_Q8_WMMA_MAX_BATCH: u32 = 16;
pub const DF_Q8_WMMA_MAX_GRID_WG: u32 = (1 << 24) - 1;

pub const DF_NUM_Q_HEADS: u32 = 16;
pub const DF_NUM_KV_HEADS: u32 = 2;
pub const DF_HEAD_DIM: u32 = 128;
pub const DF_WINDOW: u32 = 2048;
pub const DF_SPLITS: u32 = 8;
pub const DF_COMBINE_SENTINEL: u32 = 0xFFFF_FFFF;
pub const DF_TOPK: u32 = 16;
pub const DF_LMHEAD_CHUNK_ROWS: u32 = 128;
pub const DF_LMHEAD_BATCH: u32 = 7;
pub const DF_DYN_CONV_DIM: u32 = 2048;
pub const DF_DYN_CONV_GROUPS: u32 = 128; // 128 groups x 16 channels

/// 64-byte kernarg ABI for `k_df_causal_gqa` (2-mode binary selected by `ring_end`):
///   - Pass 1 (`ring_end != 0xFFFFFFFF`): Split-KV S=8 reads `q, k_blk, v_blk, k_ring, v_ring`
///     and writes partial `PACC` to `out_f32` and `{m, l}` to `out_q8`.
///   - Pass 2 (`ring_end == 0xFFFFFFFF`): Combine reads `PACC` from `k_ring` and `PML` from `v_ring`
///     and writes optional `out_f32` and/or inline `Q8_1` to `out_q8`.
pub const DfCausalGqaKernarg = extern struct {
    out_f32: u64,
    out_q8: u64,
    q: u64,
    k_blk: u64,
    v_blk: u64,
    k_ring: u64,
    v_ring: u64,
    ring_begin: u32,
    ring_end: u32,
};

/// 48-byte kernarg ABI shared by `k_df_gemv_q4_0_b8` and `k_df_gemv_q8_b8`.
pub const DfGemvKernarg = extern struct {
    y_base: u64,
    w_ptr: u64,
    x_q8_1_base: u64,
    m: u32,
    k: u32,
    y_stride: u32,
    x_stride: u32,
    reserved: [8]u8 = @splat(0),
};

/// 48-byte kernarg ABI for `k_df_lmhead_q4_0_b7_topk16_r128`.
pub const DfLmheadTopk16Kernarg = extern struct {
    partials_val: u64,
    partials_idx: u64,
    w_q4_0: u64,
    x_q8_1_base: u64,
    m: u32,
    n_chunks: u32,
    x_stride: u32,
    reserved: u32 = 0,
};

/// 48-byte kernarg ABI for `k_df_topk16_s2_r128`.
pub const DfTopk16S2Kernarg = extern struct {
    out_val: u64,
    out_idx: u64,
    in_val: u64,
    in_idx: u64,
    n: u32,
    pad: u32 = 0,
    reserved: [8]u8 = @splat(0),
};

/// 56-byte kernarg ABI for `k_df_dyn_conv`.
pub const DfDynConvKernarg = extern struct {
    out_f32: u64,
    x: u64,
    dyn: u64,
    base: u64,
    res: u64,
    out_q8: u64,
    side: u32,
    batch: u32,
};

/// 80-byte kernarg ABI for `k_df_q8_wmma_i8` (`gfx1151`, pure INT8-WMMA `Q8_0 x Q8_1` GEMM, `B = 1..16`, Split-K).
pub const DfQ8WmmaI8Kernarg = extern struct {
    y_f32: u64,
    w_q8_0: u64,
    x_q8_1: u64,
    n: u32,
    k: u32,
    n_tok: u32,
    y_stride: u32,
    x_stride: u32,
    blk32_per_split: u32,
    split_stride: u32,
    n_nb: u32,
    reserved: [24]u8 = @splat(0),
};

comptime {
    if (@sizeOf(DfCausalGqaKernarg) != 64) @compileError("DfCausalGqaKernarg must be 64 bytes");
    if (@offsetOf(DfCausalGqaKernarg, "ring_begin") != 0x38) @compileError("ring_begin offset mismatch");
    if (@offsetOf(DfCausalGqaKernarg, "ring_end") != 0x3C) @compileError("ring_end offset mismatch");

    if (@sizeOf(DfGemvKernarg) != 48) @compileError("DfGemvKernarg must be 48 bytes");
    if (@offsetOf(DfGemvKernarg, "m") != 0x18) @compileError("m offset mismatch");
    if (@offsetOf(DfGemvKernarg, "x_stride") != 0x24) @compileError("x_stride offset mismatch");

    if (@sizeOf(DfLmheadTopk16Kernarg) != 48) @compileError("DfLmheadTopk16Kernarg must be 48 bytes");
    if (@offsetOf(DfLmheadTopk16Kernarg, "m") != 0x20) @compileError("m offset mismatch");
    if (@offsetOf(DfLmheadTopk16Kernarg, "x_stride") != 0x28) @compileError("x_stride offset mismatch");

    if (@sizeOf(DfTopk16S2Kernarg) != 48) @compileError("DfTopk16S2Kernarg must be 48 bytes");
    if (@offsetOf(DfTopk16S2Kernarg, "n") != 0x20) @compileError("n offset mismatch");

    if (@sizeOf(DfDynConvKernarg) != 56) @compileError("DfDynConvKernarg must be 56 bytes");
    if (@offsetOf(DfDynConvKernarg, "side") != 0x30) @compileError("side offset mismatch");
    if (@offsetOf(DfDynConvKernarg, "batch") != 0x34) @compileError("batch offset mismatch");

    if (@sizeOf(DfQ8WmmaI8Kernarg) != 80) @compileError("DfQ8WmmaI8Kernarg must be 80 bytes");
    if (@offsetOf(DfQ8WmmaI8Kernarg, "n") != 0x18) @compileError("DfQ8WmmaI8Kernarg.n offset mismatch");
    if (@offsetOf(DfQ8WmmaI8Kernarg, "k") != 0x1C) @compileError("DfQ8WmmaI8Kernarg.k offset mismatch");
    if (@offsetOf(DfQ8WmmaI8Kernarg, "n_tok") != 0x20) @compileError("DfQ8WmmaI8Kernarg.n_tok offset mismatch");
    if (@offsetOf(DfQ8WmmaI8Kernarg, "y_stride") != 0x24) @compileError("DfQ8WmmaI8Kernarg.y_stride offset mismatch");
    if (@offsetOf(DfQ8WmmaI8Kernarg, "x_stride") != 0x28) @compileError("DfQ8WmmaI8Kernarg.x_stride offset mismatch");
    if (@offsetOf(DfQ8WmmaI8Kernarg, "blk32_per_split") != 0x2C) @compileError("DfQ8WmmaI8Kernarg.blk32_per_split offset mismatch");
    if (@offsetOf(DfQ8WmmaI8Kernarg, "split_stride") != 0x30) @compileError("DfQ8WmmaI8Kernarg.split_stride offset mismatch");
    if (@offsetOf(DfQ8WmmaI8Kernarg, "n_nb") != 0x34) @compileError("DfQ8WmmaI8Kernarg.n_nb offset mismatch");

    if (!std.mem.eql(u8, DF_Q8_WMMA_I8_GFX1151_CONTRACT.entry, "k_df_q8_wmma_i8")) @compileError("k_df_q8_wmma_i8 entry mismatch");
    if (DF_Q8_WMMA_I8_GFX1151_CONTRACT.kernarg_bytes != @sizeOf(DfQ8WmmaI8Kernarg)) @compileError("k_df_q8_wmma_i8 kernarg_bytes mismatch");
    if (DF_Q8_WMMA_I8_GFX1151_CONTRACT.lds_bytes != 0) @compileError("k_df_q8_wmma_i8 lds_bytes mismatch");
    if (DF_Q8_WMMA_I8_GFX1151_CONTRACT.wave_size != 32) @compileError("k_df_q8_wmma_i8 wave_size mismatch");
    if (!DF_Q8_WMMA_I8_GFX1151_CONTRACT.fp_mode.isPreciseCompatible()) @compileError("k_df_q8_wmma_i8 fp_mode mismatch");
}

pub const DfQ8WmmaDispatchError = error{
    InvalidN,
    InvalidK,
    InvalidBatch,
    InvalidSplitK,
    InvalidStride,
    OffsetOverflow,
    GridOverflow,
    YTooSmall,
    WTooSmall,
    XTooSmall,
};

/// Fail-closed launch validator for `k_df_q8_wmma_i8` (`gfx1151`, pure INT8-WMMA `Q8_0 x Q8_1` GEMM).
/// Enforces shape multiples (`N % 64 == 0`, `K % 32 == 0`), batch bounds (`1 <= n_tok <= 16`),
/// exact Split-K factorization, `v_rcp_f32` grid ceiling (`< 2^24`), internal 32-bit byte offset bounds,
/// and output/weight/activation buffer sizes.
pub fn validateDfQ8WmmaI8Dispatch(
    n: u32,
    k: u32,
    n_tok: u32,
    y_stride: u32,
    x_stride: u32,
    blk32_per_split: u32,
    split_stride: u32,
    n_nb: u32,
    split_k: u32,
    y_bytes: usize,
    w_bytes: usize,
    x_bytes: usize,
) DfQ8WmmaDispatchError!void {
    if (n == 0 or (n & 63) != 0 or n_nb != (n >> 6)) return DfQ8WmmaDispatchError.InvalidN;
    if (k == 0 or (k & 31) != 0) return DfQ8WmmaDispatchError.InvalidK;
    if (n_tok == 0 or n_tok > DF_Q8_WMMA_MAX_BATCH) return DfQ8WmmaDispatchError.InvalidBatch;
    if (split_k == 0 or blk32_per_split == 0) return DfQ8WmmaDispatchError.InvalidSplitK;
    const total_blk32: u64 = @as(u64, k >> 5);
    if (@as(u64, blk32_per_split) * @as(u64, split_k) != total_blk32) return DfQ8WmmaDispatchError.InvalidSplitK;

    const grid_wg: u64 = @as(u64, n_nb) * @as(u64, split_k);
    if (grid_wg == 0 or grid_wg > DF_Q8_WMMA_MAX_GRID_WG) return DfQ8WmmaDispatchError.GridOverflow;

    const min_y_stride: u64 = @as(u64, n) * 4;
    const min_x_stride: u64 = total_blk32 * 40;
    if (min_y_stride > std.math.maxInt(u32) or min_x_stride > std.math.maxInt(u32)) return DfQ8WmmaDispatchError.OffsetOverflow;
    if (@as(u64, y_stride) < min_y_stride or (y_stride & 3) != 0) return DfQ8WmmaDispatchError.InvalidStride;
    if (@as(u64, x_stride) < min_x_stride) return DfQ8WmmaDispatchError.InvalidStride;

    const slice_bytes: u64 = @as(u64, n_tok - 1) * @as(u64, y_stride) + min_y_stride;
    if (split_k > 1) {
        if ((split_stride & 3) != 0 or @as(u64, split_stride) < slice_bytes) return DfQ8WmmaDispatchError.InvalidStride;
    }

    // Internal 32-bit offset limits in `k_df_q8_wmma_i8.s`:
    //   - `s26 = split_id * split_stride + s24 * 4` (no carry into s5 from s26+s27)
    //   - `v30 = (n_tok - 1) * y_stride + 15 * 4`
    //   - `v6  = (n_tok - 1) * x_stride + 40` and `s26 = (split_k - 1) * blk32_per_split * 40`
    //   - `v4  = 15 * (K / 32) * 34 + 34`
    const max_y_base_off: u64 = @as(u64, split_k - 1) * @as(u64, split_stride) + @as(u64, n - 16) * 4;
    const max_y_lane_off: u64 = @as(u64, n_tok - 1) * @as(u64, y_stride) + 60;
    const max_x_lane_off: u64 = @as(u64, n_tok - 1) * @as(u64, x_stride) + 40;
    const max_x_split_off: u64 = @as(u64, split_k - 1) * @as(u64, blk32_per_split) * 40;
    const max_w_lane_off: u64 = 15 * total_blk32 * 34 + 34;
    if (max_y_base_off > std.math.maxInt(u32) or
        max_y_lane_off > std.math.maxInt(u32) or
        max_x_lane_off > std.math.maxInt(u32) or
        max_x_split_off > std.math.maxInt(u32) or
        max_w_lane_off > std.math.maxInt(u32))
    {
        return DfQ8WmmaDispatchError.OffsetOverflow;
    }

    const req_y: u64 = @as(u64, split_k - 1) * @as(u64, split_stride) + slice_bytes;
    const req_w: u64 = @as(u64, n) * total_blk32 * 34;
    const req_x: u64 = @as(u64, n_tok - 1) * @as(u64, x_stride) + min_x_stride;
    if (y_bytes < req_y) return DfQ8WmmaDispatchError.YTooSmall;
    if (w_bytes < req_w) return DfQ8WmmaDispatchError.WTooSmall;
    if (x_bytes < req_x) return DfQ8WmmaDispatchError.XTooSmall;
}

pub const DrafterKernelSpec = struct {
    entry: []const u8,
    kernarg_bytes: u32,
    lds_bytes: u32,
    wg_size: u16,
    gfx1151_rel: []const u8,
    gfx1201_rel: []const u8,
    gfx1151_asm: []const u8,
    gfx1201_asm: []const u8,
};

pub const DRAFTER_SPECS = [_]DrafterKernelSpec{
    .{
        .entry = "k_df_causal_gqa",
        .kernarg_bytes = 64,
        .lds_bytes = 0,
        .wg_size = 32,
        .gfx1151_rel = "kernels/gfx1151/k_df_causal_gqa.s",
        .gfx1201_rel = "kernels/gfx1201/k_df_causal_gqa.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/k_df_causal_gqa.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/k_df_causal_gqa.s"),
    },
    .{
        .entry = "k_df_gemv_q4_0_b8",
        .kernarg_bytes = 48,
        .lds_bytes = 0,
        .wg_size = 32,
        .gfx1151_rel = "kernels/gfx1151/k_df_gemv_q4_0_b8.s",
        .gfx1201_rel = "kernels/gfx1201/k_df_gemv_q4_0_b8.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/k_df_gemv_q4_0_b8.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/k_df_gemv_q4_0_b8.s"),
    },
    .{
        .entry = "k_df_gemv_q8_b8",
        .kernarg_bytes = 48,
        .lds_bytes = 0,
        .wg_size = 32,
        .gfx1151_rel = "kernels/gfx1151/k_df_gemv_q8_b8.s",
        .gfx1201_rel = "kernels/gfx1201/k_df_gemv_q8_b8.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/k_df_gemv_q8_b8.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/k_df_gemv_q8_b8.s"),
    },
    .{
        .entry = "k_df_lmhead_q4_0_b7_topk16_r128",
        .kernarg_bytes = 48,
        .lds_bytes = 8448,
        .wg_size = 64,
        .gfx1151_rel = "kernels/gfx1151/k_df_lmhead_q4_0_b7_topk16_r128.s",
        .gfx1201_rel = "kernels/gfx1201/k_df_lmhead_q4_0_b7_topk16_r128.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/k_df_lmhead_q4_0_b7_topk16_r128.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/k_df_lmhead_q4_0_b7_topk16_r128.s"),
    },
    .{
        .entry = "k_df_topk16_s2_r128",
        .kernarg_bytes = 48,
        .lds_bytes = 64,
        .wg_size = 256,
        .gfx1151_rel = "kernels/gfx1151/k_df_topk16_s2_r128.s",
        .gfx1201_rel = "kernels/gfx1201/k_df_topk16_s2_r128.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/k_df_topk16_s2_r128.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/k_df_topk16_s2_r128.s"),
    },
    .{
        .entry = "k_df_dyn_conv",
        .kernarg_bytes = 56,
        .lds_bytes = 0,
        .wg_size = 256,
        .gfx1151_rel = "kernels/gfx1151/k_df_dyn_conv.s",
        .gfx1201_rel = "kernels/gfx1201/k_df_dyn_conv.s",
        .gfx1151_asm = @embedFile("kernels/gfx1151/k_df_dyn_conv.s"),
        .gfx1201_asm = @embedFile("kernels/gfx1201/k_df_dyn_conv.s"),
    },
};

comptime {
    @setEvalBranchQuota(5_000_000);
    // Tie every kernarg struct size, DRAFTER_SPECS entry, and all 12 asm_contracts.tsv rows together.
    const expected_ka = [DRAFTER_SPECS.len]u32{
        @sizeOf(DfCausalGqaKernarg),
        @sizeOf(DfGemvKernarg),
        @sizeOf(DfGemvKernarg),
        @sizeOf(DfLmheadTopk16Kernarg),
        @sizeOf(DfTopk16S2Kernarg),
        @sizeOf(DfDynConvKernarg),
    };
    for (DRAFTER_SPECS, 0..) |spec, i| {
        if (spec.kernarg_bytes != expected_ka[i]) @compileError("DRAFTER_SPECS kernarg_bytes disagrees with kernarg struct @sizeOf");
        const c11 = hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, spec.gfx1151_rel);
        const c12 = hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, spec.gfx1201_rel);
        for ([_]hsaco.AsmKernelContract{ c11, c12 }) |c| {
            if (!std.mem.eql(u8, c.entry, spec.entry)) @compileError("rdna_drafter asm_contracts.tsv entry mismatch");
            if (c.kernarg_bytes != spec.kernarg_bytes) @compileError("rdna_drafter asm_contracts.tsv kernarg_bytes mismatch");
            if (c.lds_bytes != spec.lds_bytes) @compileError("rdna_drafter asm_contracts.tsv lds_bytes mismatch");
            if (c.wave_size != 32) @compileError("rdna_drafter asm_contracts.tsv wave_size must be 32");
            if (!c.fp_mode.isPreciseCompatible()) @compileError("rdna_drafter asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
}

pub const DrafterRefError = error{
    InvalidShape,
    BufferTooSmall,
    OutOfMemory,
};

// ── CPU Math-Model Reference Implementations (for tolerance-bounded hardware parity) ──

/// Reference for `k_df_dyn_conv`:
///   For t in 0..batch-1, c in 0..2047, g = c >> 4:
///     y[t, c] = (base[side, 0, c] + dyn[t, side, 0, g]) * x[t, c]
///             + (t > 0 ? (base[side, 1, c] + dyn[t, side, 1, g]) * x[t-1, c] : 0)
///             + (res != null ? res[t, c] : 0)
///   Optional fused Q8_1 quantization to `out_q8`.
pub fn dfDynConvRef(
    x: []const f32,
    dyn: []const f32,
    base: []const f32,
    res: ?[]const f32,
    out_f32: ?[]f32,
    out_q8: ?[]u8,
    side: u32,
    batch: usize,
) DrafterRefError!void {
    if (batch == 0 or side > 1) return DrafterRefError.InvalidShape;
    const d: usize = DF_DYN_CONV_DIM;
    if (x.len < batch * d or dyn.len < batch * 512 or base.len < 4 * d) return DrafterRefError.BufferTooSmall;
    if (res) |r| if (r.len < batch * d) return DrafterRefError.BufferTooSmall;
    if (out_f32) |of| if (of.len < batch * d) return DrafterRefError.BufferTooSmall;
    const q8_row_bytes: usize = (d / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (out_q8) |oq| if (oq.len < batch * q8_row_bytes) return DrafterRefError.BufferTooSmall;

    var row_buf: [DF_DYN_CONV_DIM]f32 = undefined;
    for (0..batch) |t| {
        for (0..d) |c| {
            const g = c >> 4;
            const b0 = base[(@as(usize, side) * 2 + 0) * d + c];
            const b1 = base[(@as(usize, side) * 2 + 1) * d + c];
            const d0 = dyn[t * 512 + (@as(usize, side) * 2 + 0) * DF_DYN_CONV_GROUPS + g];
            const d1 = dyn[t * 512 + (@as(usize, side) * 2 + 1) * DF_DYN_CONV_GROUPS + g];
            var y: f32 = (b0 + d0) * x[t * d + c];
            if (t > 0) {
                y = @mulAdd(f32, b1 + d1, x[(t - 1) * d + c], y);
            }
            if (res) |r| y += r[t * d + c];
            row_buf[c] = y;
            if (out_f32) |of| of[t * d + c] = y;
        }
        if (out_q8) |oq| {
            _ = qf.quantizeRow(.q8_1_f32, &row_buf, oq[t * q8_row_bytes ..][0..q8_row_bytes]) catch {
                return DrafterRefError.BufferTooSmall;
            };
        }
    }
}

/// Reference for `k_df_gemv_q4_0_b8` (`fmt = .gguf_q4_0`) and `k_df_gemv_q8_b8` (`fmt = .gguf_q8_0`).
pub fn dfGemvB8Ref(
    allocator: std.mem.Allocator,
    w_quant: []const u8,
    x_q8_1: []const u8,
    y_out: []f32,
    m: usize,
    k: usize,
    batch: usize,
    fmt: qf.QuantFormat,
) DrafterRefError!void {
    if (m == 0 or k == 0 or (k % 512) != 0 or batch == 0 or batch > 8) return DrafterRefError.InvalidShape;
    if (fmt != .gguf_q4_0 and fmt != .gguf_q8_0) return DrafterRefError.InvalidShape;
    const w_row_bytes = (k / fmt.blockSize()) * fmt.blockBytes();
    const x_row_bytes = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (w_quant.len < m * w_row_bytes or x_q8_1.len < batch * x_row_bytes or y_out.len < batch * m) {
        return DrafterRefError.BufferTooSmall;
    }

    const w_f32 = allocator.alloc(f32, k) catch return DrafterRefError.OutOfMemory;
    defer allocator.free(w_f32);
    const x_f32 = allocator.alloc(f32, batch * k) catch return DrafterRefError.OutOfMemory;
    defer allocator.free(x_f32);

    for (0..batch) |t| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[t * x_row_bytes ..][0..x_row_bytes], x_f32[t * k ..][0..k]) catch {
            return DrafterRefError.BufferTooSmall;
        };
    }

    for (0..m) |row| {
        qf.dequantizeRow(fmt, w_quant[row * w_row_bytes ..][0..w_row_bytes], w_f32) catch {
            return DrafterRefError.BufferTooSmall;
        };
        for (0..batch) |t| {
            var acc: f64 = 0.0;
            for (0..k) |ki| acc += @as(f64, w_f32[ki]) * @as(f64, x_f32[t * k + ki]);
            y_out[t * m + row] = @floatCast(acc);
        }
    }
}

fn pairBetter(va: f32, ia: u32, vb: f32, ib: u32) bool {
    if (va > vb) return true;
    if (va < vb) return false;
    return ia < ib;
}

fn selectTop16(vals: []const f32, idxs: ?[]const u32, base_idx: u32, out_v: *[DF_TOPK]f32, out_i: *[DF_TOPK]u32) void {
    var top_v: [DF_TOPK]f32 = @splat(-std.math.inf(f32));
    var top_i: [DF_TOPK]u32 = @splat(std.math.maxInt(u32));
    for (vals, 0..) |v, j| {
        const idx = if (idxs) |arr| arr[j] else base_idx + @as(u32, @intCast(j));
        if (!pairBetter(v, idx, top_v[DF_TOPK - 1], top_i[DF_TOPK - 1])) continue;
        var pos: usize = DF_TOPK - 1;
        while (pos > 0 and pairBetter(v, idx, top_v[pos - 1], top_i[pos - 1])) : (pos -= 1) {
            top_v[pos] = top_v[pos - 1];
            top_i[pos] = top_i[pos - 1];
        }
        top_v[pos] = v;
        top_i[pos] = idx;
    }
    out_v.* = top_v;
    out_i.* = top_i;
}

/// Reference for `k_df_lmhead_q4_0_b7_topk16_r128`: computes Q4_0 x Q8_1 logits per 128-row chunk
/// for `batch` (up to 7) rows and emits exact descending top-16 `(val, idx)` partials per chunk.
pub fn dfLmheadTopk16Ref(
    allocator: std.mem.Allocator,
    w_q4_0: []const u8,
    x_q8_1: []const u8,
    partials_val: []f32,
    partials_idx: []u32,
    vocab: usize,
    k: usize,
    batch: usize,
) DrafterRefError!void {
    if (vocab == 0 or k == 0 or (k % 32) != 0 or batch == 0 or batch > DF_LMHEAD_BATCH) {
        return DrafterRefError.InvalidShape;
    }
    const n_chunks = (vocab + DF_LMHEAD_CHUNK_ROWS - 1) / DF_LMHEAD_CHUNK_ROWS;
    const w_row_bytes = (k / 32) * qf.QuantFormat.gguf_q4_0.blockBytes();
    const x_row_bytes = (k / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (w_q4_0.len < vocab * w_row_bytes or
        x_q8_1.len < batch * x_row_bytes or
        partials_val.len < batch * n_chunks * DF_TOPK or
        partials_idx.len < batch * n_chunks * DF_TOPK)
    {
        return DrafterRefError.BufferTooSmall;
    }

    const w_f32 = allocator.alloc(f32, k) catch return DrafterRefError.OutOfMemory;
    defer allocator.free(w_f32);
    const x_f32 = allocator.alloc(f32, batch * k) catch return DrafterRefError.OutOfMemory;
    defer allocator.free(x_f32);
    for (0..batch) |t| {
        qf.dequantizeRow(.q8_1_f32, x_q8_1[t * x_row_bytes ..][0..x_row_bytes], x_f32[t * k ..][0..k]) catch {
            return DrafterRefError.BufferTooSmall;
        };
    }

    var chunk_logits: [DF_LMHEAD_BATCH][DF_LMHEAD_CHUNK_ROWS]f32 = undefined;
    for (0..n_chunks) |ch| {
        const r0 = ch * DF_LMHEAD_CHUNK_ROWS;
        const r_len = @min(@as(usize, DF_LMHEAD_CHUNK_ROWS), vocab - r0);
        for (0..r_len) |dr| {
            const row = r0 + dr;
            qf.dequantizeRow(.gguf_q4_0, w_q4_0[row * w_row_bytes ..][0..w_row_bytes], w_f32) catch {
                return DrafterRefError.BufferTooSmall;
            };
            for (0..batch) |t| {
                var acc: f64 = 0.0;
                for (0..k) |ki| acc += @as(f64, w_f32[ki]) * @as(f64, x_f32[t * k + ki]);
                chunk_logits[t][dr] = @floatCast(acc);
            }
        }
        for (0..batch) |t| {
            var tv: [DF_TOPK]f32 = undefined;
            var ti: [DF_TOPK]u32 = undefined;
            selectTop16(chunk_logits[t][0..r_len], null, @intCast(r0), &tv, &ti);
            const off = (t * n_chunks + ch) * DF_TOPK;
            @memcpy(partials_val[off..][0..DF_TOPK], &tv);
            @memcpy(partials_idx[off..][0..DF_TOPK], &ti);
        }
    }
}

/// Reference for `k_df_topk16_s2_r128`: exact Stage-2 top-16 reduction across `n` partials per row.
pub fn dfTopk16S2Ref(
    in_val: []const f32,
    in_idx: []const u32,
    out_val: []f32,
    out_idx: []u32,
    rows: usize,
    n: usize,
) DrafterRefError!void {
    if (rows == 0 or n == 0 or n > 32768) return DrafterRefError.InvalidShape;
    if (in_val.len < rows * n or in_idx.len < rows * n or out_val.len < rows * DF_TOPK or out_idx.len < rows * DF_TOPK) {
        return DrafterRefError.BufferTooSmall;
    }
    for (0..rows) |r| {
        var tv: [DF_TOPK]f32 = undefined;
        var ti: [DF_TOPK]u32 = undefined;
        selectTop16(in_val[r * n ..][0..n], in_idx[r * n ..][0..n], 0, &tv, &ti);
        @memcpy(out_val[r * DF_TOPK ..][0..DF_TOPK], &tv);
        @memcpy(out_idx[r * DF_TOPK ..][0..DF_TOPK], &ti);
    }
}

/// Math-model reference for `k_df_causal_gqa` (Pass 1 Split-KV S=8 + Pass 2 Combine).
/// Matches the kernel's per-token sliding window (`k_df_causal_gqa.s:30-49`):
///   `lo = min(max(ring_begin, ring_end + tok - (DF_WINDOW - 1)), ring_end)`
///   `n_ring_tok = ring_end - lo`
/// so every query token `tok` attends to at most `DF_WINDOW` (2048) keys (`n_ring_tok + tok + 1 <= 2048`),
/// dropping the oldest `tok + 1` ring slots when the ring is full.
pub fn dfCausalGqaRef(
    q: []const f32, // [batch, 16, 128]
    k_blk: []const f32, // [batch, 2, 128]
    v_blk: []const f32, // [batch, 2, 128]
    k_ring: []const f32, // [window, 2, 128]
    v_ring: []const f32, // [window, 2, 128]
    ring_begin: u32,
    ring_end: u32,
    batch: usize,
    out_f32: ?[]f32,
    out_q8: ?[]u8,
) DrafterRefError!void {
    if (batch == 0 or ring_end < ring_begin) return DrafterRefError.InvalidShape;
    const total_ring: usize = @intCast(ring_end - ring_begin);
    if (total_ring > DF_WINDOW) return DrafterRefError.InvalidShape;
    const hq: usize = DF_NUM_Q_HEADS;
    const hkv: usize = DF_NUM_KV_HEADS;
    const hd: usize = DF_HEAD_DIM;
    const row_d: usize = hq * hd; // 2048
    if (q.len < batch * row_d or k_blk.len < batch * hkv * hd or v_blk.len < batch * hkv * hd) {
        return DrafterRefError.BufferTooSmall;
    }
    if (total_ring > 0 and (k_ring.len < DF_WINDOW * hkv * hd or v_ring.len < DF_WINDOW * hkv * hd)) {
        return DrafterRefError.BufferTooSmall;
    }
    const q8_row_bytes = (row_d / 32) * qf.QuantFormat.q8_1_f32.blockBytes();
    if (out_f32) |of| if (of.len < batch * row_d) return DrafterRefError.BufferTooSmall;
    if (out_q8) |oq| if (oq.len < batch * q8_row_bytes) return DrafterRefError.BufferTooSmall;

    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    var row_buf: [DF_NUM_Q_HEADS * DF_HEAD_DIM]f32 = undefined;

    const rb64: u64 = ring_begin;
    const re64: u64 = ring_end;

    for (0..batch) |tok| {
        // Exact per-token sliding window clip: lo = min(max(ring_begin, ring_end + tok - 2047), ring_end).
        const win_floor: u64 = (re64 + @as(u64, tok)) -| @as(u64, DF_WINDOW - 1);
        const lo: u64 = @min(@max(rb64, win_floor), re64);
        const n_ring: usize = @intCast(re64 - lo);
        const total_keys: usize = n_ring + tok + 1;
        for (0..hq) |h| {
            const kvh = h / (hq / hkv);
            const q_vec = q[(tok * hq + h) * hd ..][0..hd];

            // Pass 1: 8 strided splits
            var pacc: [DF_SPLITS][DF_HEAD_DIM]f64 = undefined;
            var pm: [DF_SPLITS]f64 = @splat(-std.math.inf(f64));
            var pl: [DF_SPLITS]f64 = @splat(0.0);

            for (0..DF_SPLITS) |sp| {
                @memset(&pacc[sp], 0.0);
                var ki: usize = sp;
                while (ki < total_keys) : (ki += DF_SPLITS) {
                    const kv_k: []const f32 = if (ki < n_ring) blk: {
                        const slot: usize = @intCast((lo + @as(u64, ki)) & @as(u64, DF_WINDOW - 1));
                        break :blk k_ring[(slot * hkv + kvh) * hd ..][0..hd];
                    } else blk: {
                        const bt = ki - n_ring;
                        break :blk k_blk[(bt * hkv + kvh) * hd ..][0..hd];
                    };
                    const kv_v: []const f32 = if (ki < n_ring) blk: {
                        const slot: usize = @intCast((lo + @as(u64, ki)) & @as(u64, DF_WINDOW - 1));
                        break :blk v_ring[(slot * hkv + kvh) * hd ..][0..hd];
                    } else blk: {
                        const bt = ki - n_ring;
                        break :blk v_blk[(bt * hkv + kvh) * hd ..][0..hd];
                    };

                    var dot: f64 = 0.0;
                    for (0..hd) |d| dot += @as(f64, q_vec[d]) * @as(f64, kv_k[d]);
                    const score = dot * inv_sqrt_d;
                    if (pl[sp] == 0.0) {
                        pm[sp] = score;
                        pl[sp] = 1.0;
                        for (0..hd) |d| pacc[sp][d] = @as(f64, kv_v[d]);
                    } else if (score > pm[sp]) {
                        const alpha = @exp(pm[sp] - score);
                        pl[sp] = pl[sp] * alpha + 1.0;
                        for (0..hd) |d| pacc[sp][d] = pacc[sp][d] * alpha + @as(f64, kv_v[d]);
                        pm[sp] = score;
                    } else {
                        const w = @exp(score - pm[sp]);
                        pl[sp] += w;
                        for (0..hd) |d| pacc[sp][d] += w * @as(f64, kv_v[d]);
                    }
                }
            }

            // Pass 2: exact log-sum-exp combine across splits
            var m_tot: f64 = -std.math.inf(f64);
            for (0..DF_SPLITS) |sp| {
                if (pl[sp] > 0.0 and pm[sp] > m_tot) m_tot = pm[sp];
            }
            var l_tot: f64 = 0.0;
            var acc_tot: [DF_HEAD_DIM]f64 = @splat(0.0);
            for (0..DF_SPLITS) |sp| {
                if (pl[sp] <= 0.0) continue;
                const s = @exp(pm[sp] - m_tot);
                l_tot += pl[sp] * s;
                for (0..hd) |d| acc_tot[d] += pacc[sp][d] * s;
            }
            const inv_l = if (l_tot > 0.0) 1.0 / l_tot else 0.0;
            for (0..hd) |d| {
                const v: f32 = @floatCast(acc_tot[d] * inv_l);
                row_buf[h * hd + d] = v;
                if (out_f32) |of| of[tok * row_d + h * hd + d] = v;
            }
        }
        if (out_q8) |oq| {
            _ = qf.quantizeRow(.q8_1_f32, &row_buf, oq[tok * q8_row_bytes ..][0..q8_row_bytes]) catch {
                return DrafterRefError.BufferTooSmall;
            };
        }
    }
}

// ── Tests: Manifest, Provenance (all 12 .s blobs + mutants), and CPU References ──

test "quickgroup-rdna-drafter: manifests, 13 contracts, and provenance + tampered mutants" {
    const a = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 6), DRAFTER_SPECS.len);

    var blobs: [DRAFTER_SPECS.len * 2 + 1]hsaco.ProvenanceBlob = undefined;
    for (DRAFTER_SPECS, 0..) |spec, i| {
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
    try std.testing.expectEqual(
        common_header.backends_tsv.UnitMathMode.precise,
        try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, DF_Q8_WMMA_I8_GFX1151_REL),
    );
    blobs[DRAFTER_SPECS.len * 2] = .{ .local_path = DF_Q8_WMMA_I8_GFX1151_REL, .bytes = DF_Q8_WMMA_I8_GFX1151_ASM };

    const pins = [_]hsaco.ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_PR104 },
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_63FD4BB },
    };
    try hsaco.verifyProvenanceTsv(&blobs, &pins, PROVENANCE_MANIFEST);

    // Tampered mutant check on first and last blobs (includes k_df_q8_wmma_i8).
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

test "quickgroup-rdna-drafter: validateDfQ8WmmaI8Dispatch enforces shape, batch, split-K, and buffer bounds" {
    const big = std.math.maxInt(usize);
    // Valid single-split DFlash-2 shape: N=2048, K=10240, B=8, split_k=1
    try validateDfQ8WmmaI8Dispatch(2048, 10240, 8, 2048 * 4, (10240 / 32) * 40, 10240 / 32, 0, 2048 / 64, 1, 8 * 2048 * 4, 2048 * (10240 / 32) * 34, 8 * (10240 / 32) * 40);
    // Valid full-vocab output.weight shape: N=248320, K=2048, B=6, split_k=1 (540 MB W_q8_0)
    try validateDfQ8WmmaI8Dispatch(248320, 2048, 6, 248320 * 4, 64 * 40, 64, 0, 248320 / 64, 1, 6 * 248320 * 4, @as(usize, 248320) * 64 * 34, 6 * 64 * 40);
    // Valid split_k=4 with padded y_stride & x_stride
    try validateDfQ8WmmaI8Dispatch(2048, 10240, 16, 2112 * 4, 320 * 40 + 64, 80, 16 * 2112 * 4, 32, 4, 4 * 16 * 2112 * 4, 2048 * 320 * 34, 16 * (320 * 40 + 64));

    // Boundary rejections:
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidN, validateDfQ8WmmaI8Dispatch(63, 2048, 8, 256, 2560, 64, 0, 0, 1, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidN, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 256, 2560, 64, 0, 2, 1, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidK, validateDfQ8WmmaI8Dispatch(64, 48, 8, 256, 2560, 1, 0, 1, 1, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidBatch, validateDfQ8WmmaI8Dispatch(64, 2048, 0, 256, 2560, 64, 0, 1, 1, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidBatch, validateDfQ8WmmaI8Dispatch(64, 2048, 17, 256, 2560, 64, 0, 1, 1, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidSplitK, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 256, 2560, 0, 0, 1, 1, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidSplitK, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 256, 2560, 30, 8 * 256, 1, 2, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidStride, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 252, 2560, 64, 0, 1, 1, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidStride, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 256, 2559, 64, 0, 1, 1, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.InvalidStride, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 256, 2560, 32, 8 * 256 - 4, 1, 2, big, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.YTooSmall, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 256, 2560, 64, 0, 1, 1, 8 * 256 - 4, big, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.WTooSmall, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 256, 2560, 64, 0, 1, 1, big, 64 * 64 * 34 - 1, big));
    try std.testing.expectError(DfQ8WmmaDispatchError.XTooSmall, validateDfQ8WmmaI8Dispatch(64, 2048, 8, 256, 2560, 64, 0, 1, 1, big, big, 8 * 2560 - 1));
}

test "quickgroup-rdna-drafter: dfDynConvRef, dfGemvB8Ref, dfLmheadTopk16Ref->S2, and dfCausalGqaRef" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5153_4446_4c41_5348);
    const rng = prng.random();

    // 1. Dynamic 2-tap grouped conv + residual + Q8_1
    {
        const batch: usize = 3;
        const d: usize = DF_DYN_CONV_DIM;
        const x = try a.alloc(f32, batch * d);
        defer a.free(x);
        const dyn = try a.alloc(f32, batch * 512);
        defer a.free(dyn);
        const base = try a.alloc(f32, 4 * d);
        defer a.free(base);
        const res = try a.alloc(f32, batch * d);
        defer a.free(res);
        const out_f = try a.alloc(f32, batch * d);
        defer a.free(out_f);
        const out_q = try a.alloc(u8, batch * (d / 32) * 40);
        defer a.free(out_q);

        for (x) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
        for (dyn) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        for (base) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        for (res) |*v| v.* = (rng.float(f32) - 0.5) * 1.0;

        try dfDynConvRef(x, dyn, base, res, out_f, out_q, 1, batch);
        // Spot check t=0 (no t-1 term) and t=2 (with t-1 term)
        const c: usize = 37;
        const g: usize = c >> 4;
        const exp0 = (base[2 * d + c] + dyn[2 * DF_DYN_CONV_GROUPS + g]) * x[c] + res[c];
        try std.testing.expectApproxEqAbs(exp0, out_f[c], 1e-6);
        const exp2 = (base[2 * d + c] + dyn[2 * 512 + 2 * DF_DYN_CONV_GROUPS + g]) * x[2 * d + c] +
            (base[3 * d + c] + dyn[2 * 512 + 3 * DF_DYN_CONV_GROUPS + g]) * x[1 * d + c] + res[2 * d + c];
        try std.testing.expectApproxEqAbs(exp2, out_f[2 * d + c], 1e-6);
    }

    // 2. B=8 Q4_0 and Q8_0 GEMV reference
    {
        const m: usize = 8;
        const k: usize = 512;
        const batch: usize = 4;
        const x_f32 = try a.alloc(f32, batch * k);
        defer a.free(x_f32);
        for (x_f32) |*v| v.* = (rng.float(f32) - 0.5) * 1.0;
        const x_q8 = try a.alloc(u8, batch * (k / 32) * 40);
        defer a.free(x_q8);
        for (0..batch) |t| _ = try qf.quantizeRow(.q8_1_f32, x_f32[t * k ..][0..k], x_q8[t * (k / 32) * 40 ..][0 .. (k / 32) * 40]);

        for ([_]qf.QuantFormat{ .gguf_q4_0, .gguf_q8_0 }) |fmt| {
            const w_src = try a.alloc(f32, m * k);
            defer a.free(w_src);
            for (w_src) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
            const w_rb = (k / fmt.blockSize()) * fmt.blockBytes();
            const w_q = try a.alloc(u8, m * w_rb);
            defer a.free(w_q);
            for (0..m) |r| _ = try qf.quantizeRow(fmt, w_src[r * k ..][0..k], w_q[r * w_rb ..][0..w_rb]);

            const y = try a.alloc(f32, batch * m);
            defer a.free(y);
            try dfGemvB8Ref(a, w_q, x_q8, y, m, k, batch, fmt);
            for (0..batch) |t| {
                for (0..m) |r| {
                    var ref: f64 = 0.0;
                    for (0..k) |ki| ref += @as(f64, w_src[r * k + ki]) * @as(f64, x_f32[t * k + ki]);
                    try std.testing.expect(@abs(@as(f64, y[t * m + r]) - ref) < 0.75);
                }
            }
        }
    }

    // 3. End-to-end LM head chunked top-16 -> Stage 2 top-16 vs brute-force exact top-16
    {
        const vocab: usize = 300; // 3 chunks (128, 128, 44)
        const n_chunks: usize = 3;
        const k: usize = 64;
        const batch: usize = 2;
        const x_f32 = try a.alloc(f32, batch * k);
        defer a.free(x_f32);
        for (x_f32) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;
        const x_q8 = try a.alloc(u8, batch * (k / 32) * 40);
        defer a.free(x_q8);
        for (0..batch) |t| _ = try qf.quantizeRow(.q8_1_f32, x_f32[t * k ..][0..k], x_q8[t * (k / 32) * 40 ..][0 .. (k / 32) * 40]);

        const w_rb = (k / 32) * 18;
        const w_q = try a.alloc(u8, vocab * w_rb);
        defer a.free(w_q);
        const w_row = try a.alloc(f32, k);
        defer a.free(w_row);
        for (0..vocab) |r| {
            for (w_row) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
            _ = try qf.quantizeRow(.gguf_q4_0, w_row, w_q[r * w_rb ..][0..w_rb]);
        }

        const p_val = try a.alloc(f32, batch * n_chunks * DF_TOPK);
        defer a.free(p_val);
        const p_idx = try a.alloc(u32, batch * n_chunks * DF_TOPK);
        defer a.free(p_idx);
        try dfLmheadTopk16Ref(a, w_q, x_q8, p_val, p_idx, vocab, k, batch);

        const f_val = try a.alloc(f32, batch * DF_TOPK);
        defer a.free(f_val);
        const f_idx = try a.alloc(u32, batch * DF_TOPK);
        defer a.free(f_idx);
        try dfTopk16S2Ref(p_val, p_idx, f_val, f_idx, batch, n_chunks * DF_TOPK);

        // Compare against brute-force full-vocab exact top-16
        const all_logits = try a.alloc(f32, vocab);
        defer a.free(all_logits);
        const x_deq = try a.alloc(f32, k);
        defer a.free(x_deq);
        for (0..batch) |t| {
            try qf.dequantizeRow(.q8_1_f32, x_q8[t * (k / 32) * 40 ..][0 .. (k / 32) * 40], x_deq);
            for (0..vocab) |r| {
                try qf.dequantizeRow(.gguf_q4_0, w_q[r * w_rb ..][0..w_rb], w_row);
                var acc: f64 = 0.0;
                for (0..k) |ki| acc += @as(f64, w_row[ki]) * @as(f64, x_deq[ki]);
                all_logits[r] = @floatCast(acc);
            }
            var bv: [DF_TOPK]f32 = undefined;
            var bi: [DF_TOPK]u32 = undefined;
            selectTop16(all_logits, null, 0, &bv, &bi);
            try std.testing.expectEqualSlices(u32, &bi, f_idx[t * DF_TOPK ..][0..DF_TOPK]);
            try std.testing.expectEqualSlices(f32, &bv, f_val[t * DF_TOPK ..][0..DF_TOPK]);
        }
    }

    // 4. Split-KV S=8 + Combine causal GQA vs monolithic single-pass causal GQA (including ring wrap)
    {
        const batch: usize = 3;
        const ring_begin: u32 = DF_WINDOW - 5; // wraps across window boundary!
        const ring_end: u32 = DF_WINDOW + 14; // 19 ring keys + up to 3 block keys = 22 keys (> 8 splits)
        const q = try a.alloc(f32, batch * DF_NUM_Q_HEADS * DF_HEAD_DIM);
        defer a.free(q);
        const kb = try a.alloc(f32, batch * DF_NUM_KV_HEADS * DF_HEAD_DIM);
        defer a.free(kb);
        const vb = try a.alloc(f32, batch * DF_NUM_KV_HEADS * DF_HEAD_DIM);
        defer a.free(vb);
        const kr = try a.alloc(f32, DF_WINDOW * DF_NUM_KV_HEADS * DF_HEAD_DIM);
        defer a.free(kr);
        const vr = try a.alloc(f32, DF_WINDOW * DF_NUM_KV_HEADS * DF_HEAD_DIM);
        defer a.free(vr);
        for (q) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
        for (kb) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
        for (vb) |*v| v.* = (rng.float(f32) - 0.5) * 0.6;
        @memset(kr, 0.0);
        @memset(vr, 0.0);
        for (ring_begin..ring_end) |pos| {
            const slot: usize = pos % DF_WINDOW;
            for (0 .. DF_NUM_KV_HEADS * DF_HEAD_DIM) |j| {
                kr[slot * DF_NUM_KV_HEADS * DF_HEAD_DIM + j] = (rng.float(f32) - 0.5) * 0.6;
                vr[slot * DF_NUM_KV_HEADS * DF_HEAD_DIM + j] = (rng.float(f32) - 0.5) * 0.6;
            }
        }

        const out_f = try a.alloc(f32, batch * DF_NUM_Q_HEADS * DF_HEAD_DIM);
        defer a.free(out_f);
        const out_q = try a.alloc(u8, batch * ((DF_NUM_Q_HEADS * DF_HEAD_DIM) / 32) * 40);
        defer a.free(out_q);
        try dfCausalGqaRef(q, kb, vb, kr, vr, ring_begin, ring_end, batch, out_f, out_q);

        // Monolithic direct softmax verification for tok=2, head=9 (kvh=1)
        const tok: usize = 2;
        const h: usize = 9;
        const kvh: usize = 1;
        const n_ring: usize = @intCast(ring_end - ring_begin);
        const total_keys = n_ring + tok + 1;
        const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(DF_HEAD_DIM)));
        var scores: [32]f64 = undefined;
        var max_s: f64 = -std.math.inf(f64);
        for (0..total_keys) |ki| {
            const kv_k = if (ki < n_ring)
                kr[(((@as(usize, ring_begin) + ki) % DF_WINDOW) * DF_NUM_KV_HEADS + kvh) * DF_HEAD_DIM ..][0..DF_HEAD_DIM]
            else
                kb[((ki - n_ring) * DF_NUM_KV_HEADS + kvh) * DF_HEAD_DIM ..][0..DF_HEAD_DIM];
            var dot: f64 = 0.0;
            for (0..DF_HEAD_DIM) |d| dot += @as(f64, q[(tok * DF_NUM_Q_HEADS + h) * DF_HEAD_DIM + d]) * @as(f64, kv_k[d]);
            scores[ki] = dot * inv_sqrt_d;
            if (scores[ki] > max_s) max_s = scores[ki];
        }
        var denom: f64 = 0.0;
        for (0..total_keys) |ki| {
            scores[ki] = @exp(scores[ki] - max_s);
            denom += scores[ki];
        }
        for (0..DF_HEAD_DIM) |d| {
            var num: f64 = 0.0;
            for (0..total_keys) |ki| {
                const kv_v = if (ki < n_ring)
                    vr[(((@as(usize, ring_begin) + ki) % DF_WINDOW) * DF_NUM_KV_HEADS + kvh) * DF_HEAD_DIM ..][0..DF_HEAD_DIM]
                else
                    vb[((ki - n_ring) * DF_NUM_KV_HEADS + kvh) * DF_HEAD_DIM ..][0..DF_HEAD_DIM];
                num += scores[ki] * @as(f64, kv_v[d]);
            }
            const exp_v: f32 = @floatCast(num / denom);
            try std.testing.expectApproxEqAbs(exp_v, out_f[(tok * DF_NUM_Q_HEADS + h) * DF_HEAD_DIM + d], 1e-5);
        }
    }
}

test "quickgroup-rdna-drafter: dfCausalGqaRef per-token 2048 sliding-window clip drops oldest tok+1 ring slots" {
    const a = std.testing.allocator;
    const batch: usize = 3;
    const ring_begin: u32 = 0;
    const ring_end: u32 = DF_WINDOW; // full 2048-entry ring -> steady state of long context

    const q = try a.alloc(f32, batch * DF_NUM_Q_HEADS * DF_HEAD_DIM);
    defer a.free(q);
    const kb = try a.alloc(f32, batch * DF_NUM_KV_HEADS * DF_HEAD_DIM);
    defer a.free(kb);
    const vb = try a.alloc(f32, batch * DF_NUM_KV_HEADS * DF_HEAD_DIM);
    defer a.free(vb);
    const kr = try a.alloc(f32, DF_WINDOW * DF_NUM_KV_HEADS * DF_HEAD_DIM);
    defer a.free(kr);
    const vr = try a.alloc(f32, DF_WINDOW * DF_NUM_KV_HEADS * DF_HEAD_DIM);
    defer a.free(vr);

    // Uniform Q = K = 0 so every visible key has identical softmax weight (1 / 2048).
    // Set V = 0 everywhere except huge outlier V = 1e6 at oldest ring slots 0 and 1:
    //   - tok=0: lo = max(0, 2048 + 0 - 2047) = 1 -> slot 0 MUST be excluded, slot 1 MUST be included!
    //   - tok=1: lo = max(0, 2048 + 1 - 2047) = 2 -> BOTH slot 0 and slot 1 MUST be excluded!
    //   - tok=2: lo = max(0, 2048 + 2 - 2047) = 3 -> slots 0, 1, 2 MUST be excluded!
    @memset(q, 0.0);
    @memset(kb, 0.0);
    @memset(vb, 0.0);
    @memset(kr, 0.0);
    @memset(vr, 0.0);
    vr[0 * DF_NUM_KV_HEADS * DF_HEAD_DIM + 0] = 1_000_000.0; // slot 0 (dropped by tok 0, 1, 2)
    vr[1 * DF_NUM_KV_HEADS * DF_HEAD_DIM + 0] = 2048.0; // slot 1 (seen ONLY by tok 0 -> contributes 1.0!)
    vr[2 * DF_NUM_KV_HEADS * DF_HEAD_DIM + 0] = 4096.0; // slot 2 (seen by tok 0 and tok 1 -> contributes 2.0!)

    const out_f = try a.alloc(f32, batch * DF_NUM_Q_HEADS * DF_HEAD_DIM);
    defer a.free(out_f);
    try dfCausalGqaRef(q, kb, vb, kr, vr, ring_begin, ring_end, batch, out_f, null);

    // Head 0, dim 0:
    //   tok=0 sees slots 1..2047 + blk[0] (2048 keys total): sum(V) = 2048 + 4096 = 6144 -> mean = 3.0
    //   tok=1 sees slots 2..2047 + blk[0..1] (2048 keys total): sum(V) = 4096 -> mean = 2.0
    //   tok=2 sees slots 3..2047 + blk[0..2] (2048 keys total): sum(V) = 0 -> mean = 0.0
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), out_f[0 * DF_NUM_Q_HEADS * DF_HEAD_DIM + 0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out_f[1 * DF_NUM_Q_HEADS * DF_HEAD_DIM + 0], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out_f[2 * DF_NUM_Q_HEADS * DF_HEAD_DIM + 0], 1e-6);
}
