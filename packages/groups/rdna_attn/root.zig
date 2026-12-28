// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-rdna-attn` — Native AMD RDNA assembly attention kernels (`k_qsa_topk`, #207).
//!
//! Covers `gfx1151` (Strix Halo, RDNA 3.5) and `gfx1201` (RDNA 4, build-and-inspect only until
//! physical RDNA 4 hardware is available).
//!
//! Endpoint label note: `quickpack.yaml` declares `endpoints: [hip, rdna4]` and `backends.tsv`
//! declares `hip\tprecise` (`gfx1151`) and `rdna4_hsa\tprecise` (`gfx1201`) to match
//! `quickdevice`'s current endpoint mappings (not a runtime choice between HIP and direct HSA;
//! see #310).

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

pub const QSA_TOPK_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_topk.s");
pub const QSA_TOPK_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_topk.s");
pub const QSA_SCORE_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_score.s");
pub const QSA_SCORE_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_score.s");
pub const QSA_ATTN_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_attn.s");
pub const QSA_ATTN_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_attn.s");
pub const QSA_COMBINE_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_combine.s");
pub const QSA_COMBINE_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_combine.s");
pub const QSA_ATTN_PF_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_attn_pf.s");
pub const QSA_ATTN_PF_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_attn_pf.s");

// Modern ROCm/plasm 63fd4bb Wave 1B KV16 QSA kernels (one active kernel per role per chip).
pub const PF_QSA_FATTN_KV16_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/pf_qsa_fattn_kv16.s");
pub const QSA_QK_ROPE_KV16_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_qk_rope_kv16.s");
pub const QSA_ATTN_KV16_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_attn_kv16.s");
pub const QSA_QK_ROPE_KV16_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_qk_rope_kv16.s");
pub const QSA_ATTN_KV16_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_attn_kv16.s");
pub const QSA_ATTN_PF_KV16_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_attn_pf_kv16.s");
pub const K_QSA_ATTN_PF_I8_KV16_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s");
pub const K_QSA_COMBINE_Q8_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_qsa_combine_q8.s");
pub const K_QSA_IPREP_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/k_qsa_iprep.s");

pub const PIN_PLASM_PR104: []const u8 = "03a86340fd07f29eeaeb0d4f21139b60143998b2";
pub const PIN_PLASM_63FD4BB: []const u8 = "63fd4bb1407148209e4ceb8939e872fa95b6218f";

/// Exact launch row limits for the Wave 1B KV16 QSA kernels.
/// - `k_qsa_attn_kv16`: its `qsa_attn.s` fast row division is exact ONLY for `nrows <= 64` (decode split-KV).
/// - `k_qsa_qk_rope_kv16`: `mul_hi` division is exact up to 4.7M WGs (`4_700_000 / 18 = 261_111` rows); RoPE theta `1e7` is built in.
/// - `pf_qsa_fattn_kv16`: prefill chunk size `nrows <= 2048`.
pub const ATTN_KV16_MAX_ROWS: u32 = 64;
pub const ATTN_PF_KV16_MAX_ROWS: u32 = 2048;
pub const QK_ROPE_KV16_MAX_ROWS: u32 = 261_111;
pub const FATTN_KV16_MAX_ROWS: u32 = 2048;
/// Maximum rows supported by the `gfx1151` batched `k_qsa_score` prologue (`64` sub-groups x `8` rows).
pub const QSA_SCORE_BATCHED_MAX_ROWS: u32 = 512;

/// Single-owner launch grid rule for `k_qsa_score` (`wg_x = 128`):
/// - `gfx1151` (`qsa_score.s`, `ROCm/plasm 63fd4bb`, without `QSA_SCORE_FLAT`):
///   * `1 <= nrows <= 8`: flat grid `ceil(nv_max / 128)` WGs.
///   * `9 <= nrows <= 512`: batched grid `ceil(nv_max / 128) * 64` WGs (`wg >> 6` = column WG,
///     `wg & 63` = 8-row sub-group; `nrows > 512` fails closed with `error.RowsOverflow`).
/// - `gfx1201` (`QSA_SCORE_FLAT`): flat grid `ceil(nv_max / 128)` WGs for any `nrows >= 1`.
pub fn qsaScoreGridX(is_gfx1151: bool, nrows: u32, nv_max: u32) Kv16DispatchError!u32 {
    if (nrows == 0 or nv_max == 0) return Kv16DispatchError.ZeroRows;
    const col_wgs: u32 = (nv_max + 127) / 128;
    if (is_gfx1151 and nrows > 8) {
        if (nrows > QSA_SCORE_BATCHED_MAX_ROWS) return Kv16DispatchError.RowsOverflow;
        return col_wgs * 64;
    }
    return col_wgs;
}

/// Single-owner launch grid rule for `k_qsa_iprep` (`wg_x = 256`, `gfx1151`, `ROCm/plasm 63fd4bb`):
/// - `1 <= nrows <= 8`: single workgroup (`grid_x = 1`), supports arbitrary `pos0` (including non-multiple-of-4).
/// - `nrows > 8` (batched prefill): `grid_x = ceil(nrows / 8)` WGs; requires `pos0 % 4 == 0` so every
///   4-token pooled block belongs to one workgroup (fails closed with `error.PosOverflow` otherwise).
pub fn qsaIprepGridX(nrows: u32, pos0: u32) Kv16DispatchError!u32 {
    if (nrows == 0) return Kv16DispatchError.ZeroRows;
    if (nrows <= 8) return 1;
    if ((pos0 & 3) != 0) return Kv16DispatchError.PosOverflow;
    return (nrows + 7) / 8;
}

/// 64-byte kernarg ABI for `pf_qsa_fattn_kv16` mode 0 (3-WMMA hi/lo split flash attention).
pub const PfQsaFattnKv16Kernarg = extern struct {
    q_ptr: u64,
    ks_ptr: u64,
    vs_ptr: u64,
    sel_ptr: u64,
    out_ptr: u64,
    gate_ptr: u64,
    pos0: u32,
    nrows: u32,
    scale_bits: u32,
    mode: u32,
};

/// 64-byte kernarg ABI for `pf_qsa_fattn_kv16` mode 1 (F16 K/V -> hi/lo split).
pub const PfQsaFattnKv16SplitKernarg = extern struct {
    ks_ptr: u64,
    k_cache_ptr: u64,
    v_cache_ptr: u64,
    vs_ptr: u64,
    reserved4: u64 = 0,
    reserved5: u64 = 0,
    first_block: u32,
    n_blocks: u32,
    reserved8: u32 = 0,
    mode: u32 = 1,
};

/// 80-byte kernarg ABI for `k_qsa_qk_rope_kv16` (Q/K norm + RoPE [theta=1e7] + F16 KV cache write).
pub const QsaQkRopeKv16Kernarg = extern struct {
    q_out_ptr: u64,
    gate_out_ptr: u64,
    qfull_ptr: u64,
    k_in_ptr: u64,
    v_in_ptr: u64,
    k_cache_ptr: u64,
    v_cache_ptr: u64,
    q_norm_ptr: u64,
    k_norm_ptr: u64,
    pos0: u32,
    nrows: u32,
};

comptime {
    if (@sizeOf(PfQsaFattnKv16Kernarg) != 64) @compileError("PfQsaFattnKv16Kernarg must be 64 bytes");
    if (@sizeOf(PfQsaFattnKv16SplitKernarg) != 64) @compileError("PfQsaFattnKv16SplitKernarg must be 64 bytes");
    if (@sizeOf(QsaQkRopeKv16Kernarg) != 80) @compileError("QsaQkRopeKv16Kernarg must be 80 bytes");
}

pub const PF_QSA_FATTN_KV16_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_qsa_fattn_kv16.s");
pub const QSA_QK_ROPE_KV16_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/qsa_qk_rope_kv16.s");
pub const QSA_ATTN_KV16_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/qsa_attn_kv16.s");
pub const QSA_QK_ROPE_KV16_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/qsa_qk_rope_kv16.s");
pub const QSA_ATTN_KV16_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/qsa_attn_kv16.s");
pub const QSA_ATTN_PF_KV16_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/qsa_attn_pf_kv16.s");
pub const K_QSA_ATTN_PF_I8_KV16_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s");
pub const K_QSA_COMBINE_Q8_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_qsa_combine_q8.s");
pub const K_QSA_IPREP_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/k_qsa_iprep.s");

pub const Kv16DispatchError = error{
    ZeroRows,
    RowsOverflow,
    PosOverflow,
    QTooSmall,
    KCacheTooSmall,
    VCacheTooSmall,
    SelTooSmall,
    PartOTooSmall,
    PartMlTooSmall,
    OutTooSmall,
    GateTooSmall,
    SplitScratchTooSmall,
    NormTooSmall,
};

/// Fail-closed launch validator for `k_qsa_attn_kv16` (`gfx1151` & `gfx1201`, decode split-KV).
/// Enforces `1 <= nrows <= ATTN_KV16_MAX_ROWS (64)` — its fast row division is only exact up to 64 rows.
pub fn validateQsaAttnKv16Dispatch(
    pos0: u32,
    nrows: u32,
    q_elems: usize,
    k_cache_f16_elems: usize,
    v_cache_f16_elems: usize,
    sel_u32_elems: usize,
    part_o_elems: usize,
    part_ml_elems: usize,
) Kv16DispatchError!void {
    if (nrows == 0) return Kv16DispatchError.ZeroRows;
    if (nrows > ATTN_KV16_MAX_ROWS) return Kv16DispatchError.RowsOverflow;
    const total_kv: u64 = @as(u64, pos0) + @as(u64, nrows);
    if (total_kv > std.math.maxInt(u32)) return Kv16DispatchError.PosOverflow;
    const nr: usize = @intCast(nrows);
    const kv_req: usize = @intCast(total_kv * ATTN_KV_ROW_ELEMS);
    if (q_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.QTooSmall;
    if (k_cache_f16_elems < kv_req) return Kv16DispatchError.KCacheTooSmall;
    if (v_cache_f16_elems < kv_req) return Kv16DispatchError.VCacheTooSmall;
    if (sel_u32_elems < nr * ROW_SEL_STRIDE_U32) return Kv16DispatchError.SelTooSmall;
    if (part_o_elems < nr * ATTN_Q_HEADS * ATTN_MAX_CHUNKS * ATTN_HEAD_DIM) return Kv16DispatchError.PartOTooSmall;
    if (part_ml_elems < nr * ATTN_Q_HEADS * ATTN_MAX_CHUNKS * 2) return Kv16DispatchError.PartMlTooSmall;
}

/// Fail-closed launch validator for `k_qsa_attn_pf_kv16` (`gfx1201` prefill & short-context decode).
pub fn validateQsaAttnPfKv16Dispatch(
    pos0: u32,
    nrows: u32,
    out_elems: usize,
    q_elems: usize,
    k_cache_f16_elems: usize,
    v_cache_f16_elems: usize,
    gate_elems: usize,
    sel_u32_elems: usize,
) Kv16DispatchError!void {
    if (nrows == 0) return Kv16DispatchError.ZeroRows;
    if (nrows > ATTN_PF_KV16_MAX_ROWS) return Kv16DispatchError.RowsOverflow;
    const total_kv: u64 = @as(u64, pos0) + @as(u64, nrows);
    if (total_kv > std.math.maxInt(u32)) return Kv16DispatchError.PosOverflow;
    const nr: usize = @intCast(nrows);
    const kv_req: usize = @intCast(total_kv * ATTN_KV_ROW_ELEMS);
    if (out_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.OutTooSmall;
    if (q_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.QTooSmall;
    if (k_cache_f16_elems < kv_req) return Kv16DispatchError.KCacheTooSmall;
    if (v_cache_f16_elems < kv_req) return Kv16DispatchError.VCacheTooSmall;
    if (gate_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.GateTooSmall;
    if (sel_u32_elems < nr * ROW_SEL_STRIDE_U32) return Kv16DispatchError.SelTooSmall;
}

/// Fail-closed launch validator for `k_qsa_qk_rope_kv16` (`gfx1151` & `gfx1201`; built-in `rope_theta = 1e7`).
pub fn validateQsaQkRopeKv16Dispatch(
    pos0: u32,
    nrows: u32,
    q_out_elems: usize,
    gate_out_elems: usize,
    qfull_elems: usize,
    k_in_elems: usize,
    v_in_elems: usize,
    k_cache_f16_elems: usize,
    v_cache_f16_elems: usize,
    q_norm_elems: usize,
    k_norm_elems: usize,
) Kv16DispatchError!void {
    if (nrows == 0) return Kv16DispatchError.ZeroRows;
    if (nrows > QK_ROPE_KV16_MAX_ROWS) return Kv16DispatchError.RowsOverflow;
    const total_kv: u64 = @as(u64, pos0) + @as(u64, nrows);
    if (total_kv > std.math.maxInt(u32)) return Kv16DispatchError.PosOverflow;
    const nr: usize = @intCast(nrows);
    const kv_req: usize = @intCast(total_kv * ATTN_KV_ROW_ELEMS);
    if (q_out_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.OutTooSmall;
    if (gate_out_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.GateTooSmall;
    if (qfull_elems < nr * ATTN_Q_ROW_ELEMS * 2) return Kv16DispatchError.QTooSmall;
    if (k_in_elems < nr * ATTN_KV_ROW_ELEMS) return Kv16DispatchError.KCacheTooSmall;
    if (v_in_elems < nr * ATTN_KV_ROW_ELEMS) return Kv16DispatchError.VCacheTooSmall;
    if (k_cache_f16_elems < kv_req) return Kv16DispatchError.KCacheTooSmall;
    if (v_cache_f16_elems < kv_req) return Kv16DispatchError.VCacheTooSmall;
    if (q_norm_elems < ATTN_HEAD_DIM or k_norm_elems < ATTN_HEAD_DIM) return Kv16DispatchError.NormTooSmall;
}

/// Fail-closed launch validator for `pf_qsa_fattn_kv16` (`gfx1151` prefill flash attention, mode 0).
pub fn validatePfQsaFattnKv16Dispatch(
    pos0: u32,
    nrows: u32,
    q_elems: usize,
    ks_f16_elems: usize,
    vs_f16_elems: usize,
    sel_u32_elems: usize,
    out_elems: usize,
    gate_elems: usize,
) Kv16DispatchError!void {
    if (nrows == 0) return Kv16DispatchError.ZeroRows;
    if (nrows > FATTN_KV16_MAX_ROWS) return Kv16DispatchError.RowsOverflow;
    const total_kv: u64 = @as(u64, pos0) + @as(u64, nrows);
    if (total_kv > std.math.maxInt(u32)) return Kv16DispatchError.PosOverflow;
    const nblocks: usize = @intCast((total_kv + 3) / 4);
    const nr: usize = @intCast(nrows);
    // KS: [nblocks*4][2 kv_heads][hi|lo 256] f16; VS: [nblocks][2 kv_heads][hi|lo 2][256][4] f16
    const ks_req: usize = nblocks * 4 * 2 * 512;
    const vs_req: usize = nblocks * 2 * 2 * 256 * 4;
    if (q_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.QTooSmall;
    if (ks_f16_elems < ks_req or vs_f16_elems < vs_req) return Kv16DispatchError.SplitScratchTooSmall;
    if (sel_u32_elems < nr * ROW_SEL_STRIDE_U32) return Kv16DispatchError.SelTooSmall;
    if (out_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.OutTooSmall;
    if (gate_elems < nr * ATTN_Q_ROW_ELEMS) return Kv16DispatchError.GateTooSmall;
}

/// Fail-closed launch validator for `pf_qsa_fattn_kv16` mode 1 (`gfx1151`, F16 K/V -> hi/lo split).
/// Mode 1 converts whole 4-token blocks `[first_block .. first_block + n_blocks)`, so K and V caches
/// must be readable up to `(first_block + n_blocks) * 4` rows (up to 3 rows past the last token).
pub fn validatePfQsaFattnKv16SplitDispatch(
    first_block: u32,
    n_blocks: u32,
    k_cache_f16_elems: usize,
    v_cache_f16_elems: usize,
    ks_f16_elems: usize,
    vs_f16_elems: usize,
) Kv16DispatchError!void {
    if (n_blocks == 0) return Kv16DispatchError.ZeroRows;
    const end_block: u64 = @as(u64, first_block) + @as(u64, n_blocks);
    // Kernel computes `block = first_block + wg` in u32 and reads 4 whole KV cells per block.
    if (end_block > std.math.maxInt(u32) or end_block * 4 > std.math.maxInt(u32)) return Kv16DispatchError.PosOverflow;
    const end_b: usize = @intCast(end_block);
    const kv_req: usize = end_b * 4 * ATTN_KV_ROW_ELEMS;
    const split_req: usize = end_b * 4 * 2 * 512; // 4096 f16 elems per block for both KS and VS
    if (k_cache_f16_elems < kv_req) return Kv16DispatchError.KCacheTooSmall;
    if (v_cache_f16_elems < kv_req) return Kv16DispatchError.VCacheTooSmall;
    if (ks_f16_elems < split_req or vs_f16_elems < split_req) return Kv16DispatchError.SplitScratchTooSmall;
}

/// Number of top blocks selected per query row by `k_qsa_topk`.
pub const TOPK: usize = 512;

/// Output stride per query row in `sel` (`u32` elements; 4096 bytes = 1024 x u32):
/// `[0] n_live, [1] nv, [2] mode, [3] threshold_key, [4 .. 4 + n_live) ascending block ids`.
pub const ROW_SEL_STRIDE_U32: usize = 1024;
pub const ROW_SEL_BYTES: usize = ROW_SEL_STRIDE_U32 * @sizeOf(u32);

/// Header words preceding the selected block IDs in each output row.
pub const ROW_HEADER_U32: usize = 4;

/// Maximum `ncols` handled by mode 1 (bitonic sort network); `ncols > 1024` uses mode 2 (radix).
pub const BITONIC_MAX_NCOLS: u32 = 1024;

/// Vector load alignment in f32 elements (`LOAD4` issues `global_load_b128` = 4 x f32).
pub const SCORES_VEC_ALIGN_ELEMS: usize = 4;

/// Conservative upper bound on visible blocks `nv` guaranteed not to wrap the kernel's
/// packed u16x2 histogram (`HIST[256][16]`, hardware wrap limit ~`2,080,768`; 2x headroom).
pub const MAX_VISIBLE_BLOCKS: u32 = 16 * 65535;

/// `k_qsa_score` indexer geometry: 4 query heads x 128 dims (`f32` queries, `f16` pooled keys).
pub const SCORE_HEADS: usize = 4;
pub const SCORE_HEAD_DIM: usize = 128;
pub const SCORE_Q_ROW_ELEMS: usize = SCORE_HEADS * SCORE_HEAD_DIM; // 512 f32 (2048 B)
pub const SCORE_WORKGROUP_SIZE: u16 = 128;

/// Exact `f32(1 / sqrt(128))` literal embedded in `qsa_score.s` (`v_fma_f32 ..., 0x3db504f3, ...`).
pub const SCORE_IDX_SCALE_BITS: u32 = 0x3db5_04f3;
pub const SCORE_IDX_SCALE: f32 = @bitCast(SCORE_IDX_SCALE_BITS);

/// Upper bound on `nv_max` so `v_lshlrev_b32 v2, 8, v1` (`c * 256`) + `offset:240` never wraps u32.
pub const SCORE_MAX_BLOCKS: u32 = (1 << 24) - 1;

/// 40-byte kernarg ABI for `k_qsa_score` (`kernels/gfx1151/qsa_score.s`, `kernels/gfx1201/qsa_score.s`).
pub const QsaScoreKernarg = extern struct {
    iq_ptr: u64,
    ip_ptr: u64,
    scores_ptr: u64,
    pos0: u32,
    nrows: u32,
    stride: u32,
    nv_max: u32,
};

comptime {
    if (@sizeOf(QsaScoreKernarg) != 40) @compileError("QsaScoreKernarg must be 40 bytes");
    if (@offsetOf(QsaScoreKernarg, "iq_ptr") != 0x00) @compileError("iq_ptr offset mismatch");
    if (@offsetOf(QsaScoreKernarg, "ip_ptr") != 0x08) @compileError("ip_ptr offset mismatch");
    if (@offsetOf(QsaScoreKernarg, "scores_ptr") != 0x10) @compileError("scores_ptr offset mismatch");
    if (@offsetOf(QsaScoreKernarg, "pos0") != 0x18) @compileError("pos0 offset mismatch");
    if (@offsetOf(QsaScoreKernarg, "nrows") != 0x1c) @compileError("nrows offset mismatch");
    if (@offsetOf(QsaScoreKernarg, "stride") != 0x20) @compileError("stride offset mismatch");
    if (@offsetOf(QsaScoreKernarg, "nv_max") != 0x24) @compileError("nv_max offset mismatch");
}

/// 32-byte kernarg ABI for `k_qsa_topk` (`kernels/gfx1151/qsa_topk.s`, `kernels/gfx1201/qsa_topk.s`).
pub const QsaTopkKernarg = extern struct {
    scores_ptr: u64,
    sel_ptr: u64,
    pos0: u32,
    nrows: u32,
    stride: u32,
    ncols: u32,
};

comptime {
    if (@sizeOf(QsaTopkKernarg) != 32) @compileError("QsaTopkKernarg must be 32 bytes");
    if (@offsetOf(QsaTopkKernarg, "scores_ptr") != 0x00) @compileError("scores_ptr offset mismatch");
    if (@offsetOf(QsaTopkKernarg, "sel_ptr") != 0x08) @compileError("sel_ptr offset mismatch");
    if (@offsetOf(QsaTopkKernarg, "pos0") != 0x10) @compileError("pos0 offset mismatch");
    if (@offsetOf(QsaTopkKernarg, "nrows") != 0x14) @compileError("nrows offset mismatch");
    if (@offsetOf(QsaTopkKernarg, "stride") != 0x18) @compileError("stride offset mismatch");
    if (@offsetOf(QsaTopkKernarg, "ncols") != 0x1c) @compileError("ncols offset mismatch");
}

pub const QSA_TOPK_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/qsa_topk.s");

pub const QSA_TOPK_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/qsa_topk.s");

pub const QSA_SCORE_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/qsa_score.s");

pub const QSA_SCORE_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/qsa_score.s");

/// QSA GQA attention geometry (`k_qsa_attn`, `k_qsa_combine`, `k_qsa_attn_pf`):
/// 16 Q heads grouped 8:1 onto 2 KV heads, head_dim = 256, max 33 split-K chunks of 64 cells.
pub const ATTN_Q_HEADS: usize = 16;
pub const ATTN_KV_HEADS: usize = 2;
pub const ATTN_HEAD_DIM: usize = 256;
pub const ATTN_Q_ROW_ELEMS: usize = ATTN_Q_HEADS * ATTN_HEAD_DIM; // 4096
pub const ATTN_KV_ROW_ELEMS: usize = ATTN_KV_HEADS * ATTN_HEAD_DIM; // 512
pub const ATTN_MAX_CHUNKS: usize = 33;
pub const ATTN_CHUNK_CELLS: usize = 64;
pub const ATTN_WORKGROUP_SIZE: u16 = 256;
pub const COMBINE_WORKGROUP_SIZE: u16 = 32;
pub const ATTN_MAX_ROWS_SPLIT: u32 = 992; // wg = nrows * 66 < 65536 (magic mul_hi divider exact range)

pub const ATTN_LOG2E_BITS: u32 = 0x3fb8_aa3b;
pub const ATTN_NLOG2E_BITS: u32 = 0xbfb8_aa3b;
pub const ATTN_INIT_M_BITS: u32 = 0xf100_0000; // -2^99
pub const ATTN_LOG2E: f32 = @bitCast(ATTN_LOG2E_BITS);
pub const ATTN_NLOG2E: f32 = @bitCast(ATTN_NLOG2E_BITS);
pub const ATTN_INIT_M: f32 = @bitCast(ATTN_INIT_M_BITS);

/// 64-byte kernarg ABI for `k_qsa_attn`.
pub const QsaAttnKernarg = extern struct {
    q_ptr: u64,
    k_cache_ptr: u64,
    v_cache_ptr: u64,
    sel_ptr: u64,
    part_o_ptr: u64,
    part_ml_ptr: u64,
    pos0: u32,
    nrows: u32,
    scale: f32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(QsaAttnKernarg) != 64) @compileError("QsaAttnKernarg must be 64 bytes");
    if (@offsetOf(QsaAttnKernarg, "q_ptr") != 0x00) @compileError("q_ptr offset mismatch");
    if (@offsetOf(QsaAttnKernarg, "k_cache_ptr") != 0x08) @compileError("k_cache_ptr offset mismatch");
    if (@offsetOf(QsaAttnKernarg, "v_cache_ptr") != 0x10) @compileError("v_cache_ptr offset mismatch");
    if (@offsetOf(QsaAttnKernarg, "sel_ptr") != 0x18) @compileError("sel_ptr offset mismatch");
    if (@offsetOf(QsaAttnKernarg, "part_o_ptr") != 0x20) @compileError("part_o_ptr offset mismatch");
    if (@offsetOf(QsaAttnKernarg, "part_ml_ptr") != 0x28) @compileError("part_ml_ptr offset mismatch");
    if (@offsetOf(QsaAttnKernarg, "pos0") != 0x30) @compileError("pos0 offset mismatch");
    if (@offsetOf(QsaAttnKernarg, "nrows") != 0x34) @compileError("nrows offset mismatch");
    if (@offsetOf(QsaAttnKernarg, "scale") != 0x38) @compileError("scale offset mismatch");
}

/// 40-byte kernarg ABI for `k_qsa_combine`.
pub const QsaCombineKernarg = extern struct {
    out_ptr: u64,
    gate_ptr: u64,
    part_o_ptr: u64,
    part_ml_ptr: u64,
    pos0: u32,
    nrows: u32,
};

comptime {
    if (@sizeOf(QsaCombineKernarg) != 40) @compileError("QsaCombineKernarg must be 40 bytes");
    if (@offsetOf(QsaCombineKernarg, "out_ptr") != 0x00) @compileError("out_ptr offset mismatch");
    if (@offsetOf(QsaCombineKernarg, "gate_ptr") != 0x08) @compileError("gate_ptr offset mismatch");
    if (@offsetOf(QsaCombineKernarg, "part_o_ptr") != 0x10) @compileError("part_o_ptr offset mismatch");
    if (@offsetOf(QsaCombineKernarg, "part_ml_ptr") != 0x18) @compileError("part_ml_ptr offset mismatch");
    if (@offsetOf(QsaCombineKernarg, "pos0") != 0x20) @compileError("pos0 offset mismatch");
    if (@offsetOf(QsaCombineKernarg, "nrows") != 0x24) @compileError("nrows offset mismatch");
}

/// 64-byte kernarg ABI for `k_qsa_attn_pf` (single-pass prefill QSA + fused sigmoid gate).
pub const QsaAttnPfKernarg = extern struct {
    out_ptr: u64,
    q_ptr: u64,
    k_cache_ptr: u64,
    v_cache_ptr: u64,
    gate_ptr: u64,
    sel_ptr: u64,
    pos0: u32,
    nrows: u32,
    scale: f32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(QsaAttnPfKernarg) != 64) @compileError("QsaAttnPfKernarg must be 64 bytes");
    if (@offsetOf(QsaAttnPfKernarg, "out_ptr") != 0x00) @compileError("out_ptr offset mismatch");
    if (@offsetOf(QsaAttnPfKernarg, "q_ptr") != 0x08) @compileError("q_ptr offset mismatch");
    if (@offsetOf(QsaAttnPfKernarg, "k_cache_ptr") != 0x10) @compileError("k_cache_ptr offset mismatch");
    if (@offsetOf(QsaAttnPfKernarg, "v_cache_ptr") != 0x18) @compileError("v_cache_ptr offset mismatch");
    if (@offsetOf(QsaAttnPfKernarg, "gate_ptr") != 0x20) @compileError("gate_ptr offset mismatch");
    if (@offsetOf(QsaAttnPfKernarg, "sel_ptr") != 0x28) @compileError("sel_ptr offset mismatch");
    if (@offsetOf(QsaAttnPfKernarg, "pos0") != 0x30) @compileError("pos0 offset mismatch");
    if (@offsetOf(QsaAttnPfKernarg, "nrows") != 0x34) @compileError("nrows offset mismatch");
    if (@offsetOf(QsaAttnPfKernarg, "scale") != 0x38) @compileError("scale offset mismatch");
}

pub const QSA_ATTN_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/qsa_attn.s");
pub const QSA_ATTN_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/qsa_attn.s");
pub const QSA_COMBINE_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/qsa_combine.s");
pub const QSA_COMBINE_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/qsa_combine.s");
pub const QSA_ATTN_PF_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/qsa_attn_pf.s");
pub const QSA_ATTN_PF_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/qsa_attn_pf.s");

comptime {
    for ([_]hsaco.AsmKernelContract{ QSA_TOPK_GFX1151_CONTRACT, QSA_TOPK_GFX1201_CONTRACT }) |c| {
        if (c.kernarg_bytes != @sizeOf(QsaTopkKernarg)) {
            @compileError("asm_contracts.tsv kernarg_bytes disagrees with QsaTopkKernarg");
        }
        if (!c.fp_mode.isPreciseCompatible()) {
            @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
    for ([_]hsaco.AsmKernelContract{ QSA_SCORE_GFX1151_CONTRACT, QSA_SCORE_GFX1201_CONTRACT }) |c| {
        if (c.kernarg_bytes != @sizeOf(QsaScoreKernarg)) {
            @compileError("asm_contracts.tsv kernarg_bytes disagrees with QsaScoreKernarg");
        }
        if (!c.fp_mode.isPreciseCompatible()) {
            @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
    for ([_]hsaco.AsmKernelContract{ QSA_ATTN_GFX1151_CONTRACT, QSA_ATTN_GFX1201_CONTRACT }) |c| {
        if (c.kernarg_bytes != @sizeOf(QsaAttnKernarg)) {
            @compileError("asm_contracts.tsv kernarg_bytes disagrees with QsaAttnKernarg");
        }
        if (!c.fp_mode.isPreciseCompatible()) {
            @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
    for ([_]hsaco.AsmKernelContract{ QSA_COMBINE_GFX1151_CONTRACT, QSA_COMBINE_GFX1201_CONTRACT }) |c| {
        if (c.kernarg_bytes != @sizeOf(QsaCombineKernarg)) {
            @compileError("asm_contracts.tsv kernarg_bytes disagrees with QsaCombineKernarg");
        }
        if (!c.fp_mode.isPreciseCompatible()) {
            @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
    for ([_]hsaco.AsmKernelContract{ QSA_ATTN_PF_GFX1151_CONTRACT, QSA_ATTN_PF_GFX1201_CONTRACT }) |c| {
        if (c.kernarg_bytes != @sizeOf(QsaAttnPfKernarg)) {
            @compileError("asm_contracts.tsv kernarg_bytes disagrees with QsaAttnPfKernarg");
        }
        if (!c.fp_mode.isPreciseCompatible()) {
            @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
    }
}

pub const DispatchError = error{
    ZeroRows,
    ZeroCols,
    PositionOverflow,
    VisibleExceedsCols,
    VisibleExceedsHistogramLimit,
    StrideTooSmall,
    RowOffsetOverflow,
    ScoresTooSmall,
    OutputTooSmall,
};

/// Visible block count for query row `b` starting at `pos0`: `nv = (pos0 + b + 1) >> 2`.
pub fn visibleBlocks(pos0: u32, row: u32) DispatchError!u32 {
    const r = std.math.add(u32, pos0, row) catch return DispatchError.PositionOverflow;
    const rp1 = std.math.add(u32, r, 1) catch return DispatchError.PositionOverflow;
    return rp1 >> 2;
}

/// Minimum safe float stride per row in `scores` for `max_nv`:
/// - `LOAD4` reads 4-float (`global_load_b128`) vectors whenever `4 * lane < nv - tile_base`,
///   so every row must be padded to at least `alignForward(max_nv, 4)` floats (and `>= max_nv`).
pub fn requiredRowStride(max_nv: u32) usize {
    return std.mem.alignForward(usize, @intCast(max_nv), SCORES_VEC_ALIGN_ELEMS);
}

/// Validate launch dimensions and buffer sizes against the `k_qsa_topk` hardware contract.
pub fn validateDispatch(
    pos0: u32,
    nrows: u32,
    stride: u32,
    ncols: u32,
    scores_len: usize,
    sel_len_u32: usize,
) DispatchError!void {
    if (nrows == 0) return DispatchError.ZeroRows;
    if (ncols == 0) return DispatchError.ZeroCols;

    const last_nv = try visibleBlocks(pos0, nrows - 1);
    if (last_nv > ncols) return DispatchError.VisibleExceedsCols;
    if (last_nv > MAX_VISIBLE_BLOCKS) return DispatchError.VisibleExceedsHistogramLimit;

    // 32-bit byte offset check matching `s_mul_i32 s28, s2, s10; s_lshl_b32 s28, s28, 2` and
    // `s_lshl_b32 s28, s2, 12` in `qsa_topk.s`.
    const max_row: u64 = @as(u64, nrows - 1);
    if (max_row * @as(u64, stride) * 4 > std.math.maxInt(u32)) return DispatchError.RowOffsetOverflow;
    if (max_row * @as(u64, ROW_SEL_BYTES) > std.math.maxInt(u32)) return DispatchError.RowOffsetOverflow;

    const min_stride = requiredRowStride(last_nv);
    if (@as(usize, stride) < min_stride) return DispatchError.StrideTooSmall;

    const req_scores = std.math.mul(usize, @intCast(nrows), @intCast(stride)) catch return DispatchError.RowOffsetOverflow;
    if (scores_len < req_scores) return DispatchError.ScoresTooSmall;

    const req_sel = std.math.mul(usize, @intCast(nrows), ROW_SEL_STRIDE_U32) catch return DispatchError.RowOffsetOverflow;
    if (sel_len_u32 < req_sel) return DispatchError.OutputTooSmall;
}

/// Exact order-preserving `u32` key transform (`OKEY` macro in `qsa_topk.s` lines 57-61):
///   `tmp = (@as(i32, @bitCast(bits)) >> 31) | 0x80000000`
///   `key = bits ^ tmp`
/// Note exact special-float mapping of the hardware macro:
///   - `-NaN` (`0xff800001..0xffffffff`) -> `0x00000000..0x007ffffe` (below `-inf`)
///   - `-inf` (`0xff800000`) -> `0x007fffff`
///   - `-0.0` (`0x80000000`) -> `0x7fffffff` (strictly below `+0.0`)
///   - `+0.0` (`0x00000000`) -> `0x80000000`
///   - `+inf` (`0x7f800000`) -> `0xff800000`
///   - `+NaN` (`0x7f800001..0x7fffffff`) -> `0xff800001..0xffffffff` (above `+inf`)
pub fn okey(val: f32) u32 {
    const bits: u32 = @bitCast(val);
    const sign_mask: u32 = @bitCast(@as(i32, @bitCast(bits)) >> 31);
    return bits ^ (sign_mask | 0x8000_0000);
}

fn nextPow2(x: u32) usize {
    var p: usize = 1;
    while (p < x) : (p <<= 1) {}
    return p;
}

/// Single-owner exact CPU reference for `k_qsa_topk` (`gfx1151` and `gfx1201`), matching all three
/// hardware modes step-for-step:
///   - Mode 0 (`nv <= 512`): dense; writes header `[nv, nv, 0, 0]` only.
///   - Mode 1 (`nv > 512 && ncols <= 1024`): exact bitonic argsort network (`k = 2..nextPow2(ncols)`,
///     `j = k/2..1`, ascending/descending half rules with `v_cmp_lt_f32`/`v_cmp_gt_f32` NaN
///     non-swapping semantics and `-inf` padding for `nv <= c < ncols`), flags the first
///     `min(ncols, 512)` live indices (`< nv`), compacts ascending into `sel[4 .. 4 + n_live)`,
///     and writes header `[n_live, nv, 1, 0]`.
///   - Mode 2 (`nv > 512 && ncols > 1024`): exact 4-pass 8-bit radix select over `0..nv-1` using
///     `okey`, choosing largest `bin >= 1` whose upper-tail count reaches `rank` (or `0`), gathering
///     all `key > threshold` and the lowest `rank` columns with `key == threshold` in ascending order,
///     and writing header `[n_live, nv, 2, threshold]`.
pub fn qsaTopkRef(
    scores: []const f32,
    sel: []u32,
    pos0: u32,
    nrows: u32,
    stride: u32,
    ncols: u32,
) DispatchError!void {
    try validateDispatch(pos0, nrows, stride, ncols, scores.len, sel.len);

    for (0..nrows) |row_idx| {
        const b: u32 = @intCast(row_idx);
        const nv: u32 = try visibleBlocks(pos0, b);
        const s_row = scores[row_idx * @as(usize, stride) ..];
        const out_row = sel[row_idx * ROW_SEL_STRIDE_U32 ..][0..ROW_SEL_STRIDE_U32];

        // Mode 0: dense (nv <= 512)
        if (nv <= TOPK) {
            out_row[0] = nv;
            out_row[1] = nv;
            out_row[2] = 0;
            out_row[3] = 0;
            continue;
        }

        // Mode 1: bitonic sort network (nv > 512 && ncols <= 1024)
        if (ncols <= BITONIC_MAX_NCOLS) {
            const ncols_pad = nextPow2(ncols);
            var idx_arr: [BITONIC_MAX_NCOLS]u32 = undefined;
            var val_arr: [BITONIC_MAX_NCOLS]f32 = undefined;
            var flag_arr: [BITONIC_MAX_NCOLS]bool = @splat(false);

            const neg_inf: f32 = @bitCast(@as(u32, 0xff80_0000));
            for (0..ncols_pad) |t| {
                idx_arr[t] = @intCast(t);
                val_arr[t] = if (t < nv) s_row[t] else neg_inf;
            }

            var k: usize = 2;
            while (k <= ncols_pad) : (k <<= 1) {
                var j: usize = k >> 1;
                while (j > 0) : (j >>= 1) {
                    for (0..ncols_pad) |col| {
                        const ixj = col ^ j;
                        if (ixj <= col) continue;
                        const d_col = idx_arr[col];
                        const d_ixj = idx_arr[ixj];
                        const x_col = val_arr[col];
                        const x_ixj = val_arr[ixj];
                        const asc_half = (col & k) == 0;
                        const do_swap = if (asc_half)
                            (d_col >= ncols) or (d_ixj < ncols and (x_col < x_ixj or (x_col == x_ixj and d_col > d_ixj)))
                        else
                            (d_ixj >= ncols) or (d_col < ncols and (x_col > x_ixj or (x_col == x_ixj and d_col < d_ixj)));
                        if (do_swap) {
                            idx_arr[col] = d_ixj;
                            idx_arr[ixj] = d_col;
                            val_arr[col] = x_ixj;
                            val_arr[ixj] = x_col;
                        }
                    }
                }
            }

            const take: usize = @min(@as(usize, ncols), TOPK);
            for (0..take) |t| {
                const c = idx_arr[t];
                if (c < nv) flag_arr[c] = true;
            }

            var n_live: u32 = 0;
            for (0..nv) |c| {
                if (flag_arr[c]) {
                    out_row[ROW_HEADER_U32 + n_live] = @intCast(c);
                    n_live += 1;
                }
            }
            out_row[0] = n_live;
            out_row[1] = nv;
            out_row[2] = 1;
            out_row[3] = 0;
            continue;
        }

        // Mode 2: 4-pass 8-bit radix select over c in 0..nv-1
        var prefix: u32 = 0;
        var mask: u32 = 0;
        var rank: u32 = TOPK;

        var pass: usize = 0;
        while (pass < 4) : (pass += 1) {
            const shift: u5 = @intCast(24 - pass * 8);
            var hist: [256]u32 = @splat(0);
            for (0..nv) |c| {
                const key = okey(s_row[c]);
                if ((key & mask) == prefix) {
                    hist[(key >> shift) & 0xff] += 1;
                }
            }
            // Choose largest bin >= 1 whose cumulative count from 255 down reaches `rank`
            // (matching `qsa_topk.s`: `cand = -1` -> `max(0, cand)` -> bin 0 when none >= 1 reaches).
            var acc: u32 = 0;
            var chosen: u32 = 0;
            var chosen_T: u32 = 0;
            var found = false;
            var bin: usize = 255;
            while (bin >= 1) : (bin -= 1) {
                acc += hist[bin];
                if (!found and acc >= rank) {
                    chosen = @intCast(bin);
                    chosen_T = acc;
                    found = true;
                }
            }
            const total_all = acc + hist[0];
            if (!found) {
                chosen = 0;
                chosen_T = total_all;
            }
            const above = chosen_T - hist[chosen];
            rank = rank - above;
            prefix |= chosen << shift;
            mask |= @as(u32, 0xff) << shift;
        }

        const threshold = prefix;
        var greater_cnt: u32 = 0;
        var tie_cnt: u32 = 0;
        for (0..nv) |c| {
            const key = okey(s_row[c]);
            if (key > threshold) {
                greater_cnt += 1;
            } else if (key == threshold) {
                tie_cnt += 1;
            }
        }
        const n_live: u32 = greater_cnt + @min(tie_cnt, rank);
        out_row[0] = n_live;
        out_row[1] = nv;
        out_row[2] = 2;
        out_row[3] = threshold;

        // In-order gather: slot = G(c) + min(T(c), rank)
        var g_seen: u32 = 0;
        var t_seen: u32 = 0;
        for (0..nv) |c| {
            const key = okey(s_row[c]);
            if (key > threshold) {
                const slot = g_seen + @min(t_seen, rank);
                out_row[ROW_HEADER_U32 + slot] = @intCast(c);
                g_seen += 1;
            } else if (key == threshold) {
                if (t_seen < rank) {
                    const slot = g_seen + t_seen;
                    out_row[ROW_HEADER_U32 + slot] = @intCast(c);
                }
                t_seen += 1;
            }
        }
    }
}

pub const ScoreDispatchError = error{
    ZeroRows,
    ZeroBlocks,
    PositionOverflow,
    BlocksOverflow,
    StrideTooSmall,
    RowOffsetOverflow,
    QueryTooSmall,
    KeysTooSmall,
    ScoresTooSmall,
};

/// Workgroup count (`grid_x = workgroups_x * 128`) for `k_qsa_score`.
pub fn scoreWorkgroupsX(nv_max: u32) u32 {
    return (nv_max + SCORE_WORKGROUP_SIZE - 1) / SCORE_WORKGROUP_SIZE;
}

/// Validate launch dimensions and buffer sizes against the `k_qsa_score` hardware contract.
pub fn validateScoreDispatch(
    pos0: u32,
    nrows: u32,
    stride: u32,
    nv_max: u32,
    iq_len: usize,
    ip_len: usize,
    scores_len: usize,
) ScoreDispatchError!void {
    if (nrows == 0) return ScoreDispatchError.ZeroRows;
    if (nv_max == 0) return ScoreDispatchError.ZeroBlocks;
    if (nv_max > SCORE_MAX_BLOCKS) return ScoreDispatchError.BlocksOverflow;
    _ = visibleBlocks(pos0, nrows - 1) catch return ScoreDispatchError.PositionOverflow;
    if (stride < nv_max) return ScoreDispatchError.StrideTooSmall;
    // `s_lshl_b32 s22, s12, 2` computes score row stride in bytes as u32.
    if (@as(u64, stride) * 4 > std.math.maxInt(u32)) return ScoreDispatchError.RowOffsetOverflow;

    const req_iq = std.math.mul(usize, @intCast(nrows), SCORE_Q_ROW_ELEMS) catch return ScoreDispatchError.RowOffsetOverflow;
    if (iq_len < req_iq) return ScoreDispatchError.QueryTooSmall;

    const req_ip = std.math.mul(usize, @intCast(nv_max), SCORE_HEAD_DIM) catch return ScoreDispatchError.RowOffsetOverflow;
    if (ip_len < req_ip) return ScoreDispatchError.KeysTooSmall;

    const req_scores = std.math.mul(usize, @intCast(nrows), @intCast(stride)) catch return ScoreDispatchError.RowOffsetOverflow;
    if (scores_len < req_scores) return ScoreDispatchError.ScoresTooSmall;
}

/// Exact hardware `v_max_f32(0, x)` (`ieee_mode=0` on GFX1151) / `v_max_num_f32(0, x)` (GFX1201):
/// returns `+0.0f` for NaN, `-0.0f`, and negative values; otherwise returns `x`.
pub fn hwMaxZeroF32(x: f32) f32 {
    if (std.math.isNan(x) or x <= 0.0) return 0.0;
    return x;
}

/// Single-owner bit-exact hardware-order CPU reference for `k_qsa_score` (`gfx1151` and `gfx1201`).
///
/// Models every floating-point instruction in `qsa_score.s` in exact order (zero transcendentals,
/// zero WMMA; bit-identical under D10):
///   1. For each row `b in 0..nrows` and block `c in 0..nv_max`:
///      - If `c >= nv_b = (pos0 + b + 1) >> 2`: writes `-inf` (`0xff80_0000`).
///      - Else for each head `h in 0..4`:
///        - `acc = +0.0f`; for `d in 0..128`: `acc = @mulAdd(f32, @floatCast(ip[c*128 + d]), iq[b*512 + h*128 + d], acc)`
///          (matches `v_fma_mix_f32` exact `f16 -> f32` widen + single-rounding IEEE FMA).
///        - `relu[h] = hwMaxZeroF32(acc)`.
///      - `s = +0.0f`; for `h in 0..4`: `s = @mulAdd(f32, relu[h], SCORE_IDX_SCALE, s)`.
///      - Writes `scores[b * stride + c] = s`.
///   2. Tail columns `nv_max..stride-1` in each row are left untouched.
pub fn qsaScoreRef(
    iq: []const f32,
    ip: []const f16,
    scores: []f32,
    pos0: u32,
    nrows: u32,
    stride: u32,
    nv_max: u32,
) ScoreDispatchError!void {
    try validateScoreDispatch(pos0, nrows, stride, nv_max, iq.len, ip.len, scores.len);

    const neg_inf: f32 = @bitCast(@as(u32, 0xff80_0000));
    for (0..nrows) |b| {
        const nv_b: u32 = visibleBlocks(pos0, @intCast(b)) catch return ScoreDispatchError.PositionOverflow;
        const q_row = iq[b * SCORE_Q_ROW_ELEMS ..][0..SCORE_Q_ROW_ELEMS];
        const s_row = scores[b * @as(usize, stride) ..][0..@as(usize, stride)];

        for (0..nv_max) |c| {
            if (c >= nv_b) {
                s_row[c] = neg_inf;
                continue;
            }
            const k_row = ip[c * SCORE_HEAD_DIM ..][0..SCORE_HEAD_DIM];
            var relus: [SCORE_HEADS]f32 = undefined;
            for (0..SCORE_HEADS) |h| {
                const q_head = q_row[h * SCORE_HEAD_DIM ..][0..SCORE_HEAD_DIM];
                var acc: f32 = 0.0;
                for (0..SCORE_HEAD_DIM) |d| {
                    const kf: f32 = @floatCast(k_row[d]);
                    acc = @mulAdd(f32, kf, q_head[d], acc);
                }
                relus[h] = hwMaxZeroF32(acc);
            }
            var total: f32 = 0.0;
            for (relus) |r| {
                total = @mulAdd(f32, r, SCORE_IDX_SCALE, total);
            }
            s_row[c] = total;
        }
    }
}

pub const AttnDispatchError = error{
    ZeroRows,
    RowsOverflow,
    PositionOverflow,
    QueryTooSmall,
    KvCacheTooSmall,
    SelTooSmall,
    GateTooSmall,
    PartOTooSmall,
    PartMlTooSmall,
    OutTooSmall,
    SelectedCellOutOfRange,
};

/// Number of kept KV cells attended by position `r = pos0 + row` under the QSA cell rule:
/// dense (`nv = (r+1)>>2 <= 512`): `r + 1`; sparse (`nv > 512`): `2048 + ((r + 1) & 3)`.
pub fn attnRowCells(r: u32) u32 {
    const rp1 = r + 1;
    const nv = rp1 >> 2;
    return if (nv <= TOPK) rp1 else 2048 + (rp1 & 3);
}

/// Number of 64-cell split-K chunks for position `r` (`1..33`).
pub fn attnRowChunks(r: u32) u32 {
    return (attnRowCells(r) + 63) >> 6;
}

/// Exact hardware wave32 XOR-butterfly sum matching `qsa_attn.s` / `qsa_combine.s` / `qsa_attn_pf.s`:
/// `quad_perm:[1,0,3,2]` (`^1`), `quad_perm:[2,3,0,1]` (`^2`), `row_xmask:4` (`^4`),
/// `row_xmask:8` (`^8`), `permlanex16` (`^16`).
fn hwWaveSumXor(vals: *const [32]f32) f32 {
    var cur: [32]f32 = vals.*;
    var nxt: [32]f32 = undefined;
    inline for ([_]usize{ 1, 2, 4, 8, 16 }) |step| {
        for (0..32) |l| nxt[l] = cur[l] + cur[l ^ step];
        cur = nxt;
    }
    return cur[0];
}

fn hwWaveMaxXor(vals: *const [32]f32) f32 {
    var cur: [32]f32 = vals.*;
    var nxt: [32]f32 = undefined;
    inline for ([_]usize{ 1, 2, 4, 8, 16 }) |step| {
        for (0..32) |l| nxt[l] = @max(cur[l], cur[l ^ step]);
        cur = nxt;
    }
    return cur[0];
}

fn hwMax3(a: f32, b: f32, c: f32) f32 {
    return @max(@max(a, b), c);
}

fn qsaAttnCellId(r: u32, sel_row: []const u32, list_idx: usize) u32 {
    const rp1 = r + 1;
    const nv = rp1 >> 2;
    if (nv <= TOPK) return @intCast(list_idx);
    if (list_idx < 2048) {
        const blk = sel_row[ROW_HEADER_U32 + (list_idx >> 2)];
        return (blk << 2) + @as(u32, @intCast(list_idx & 3));
    }
    return (nv << 2) + @as(u32, @intCast(list_idx - 2048));
}

/// Core 4-cell-group online softmax pass over list range `[start_idx .. start_idx + cnt)`,
/// matching the exact per-lane FMA, XOR-butterfly dot reduction, `v_max3_f32`, `v_exp_f32`,
/// and `v_fmac_f32` accumulation order of `qsa_attn.s` and `qsa_attn_pf.s`.
fn runAttnRange(
    q_head: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    kv_head: usize,
    r: u32,
    sel_row: []const u32,
    start_idx: usize,
    cnt: usize,
    scale_log2e: f32,
    oracle: UnaryOracle,
    out_o: *[ATTN_HEAD_DIM]f32,
) AttnDispatchError!struct { m: f32, l: f32 } {
    const kv_slots = k_cache.len / ATTN_KV_ROW_ELEMS;
    var m: f32 = ATTN_INIT_M;
    var l_acc: f32 = 0.0;
    @memset(out_o, 0.0);

    var i: usize = 0;
    while (i < cnt) : (i += 4) {
        const rem = cnt - i;
        var cells: [4]usize = undefined;
        for (0..4) |s| {
            const idx = if (s < rem) start_idx + i + s else start_idx + i;
            const c = qsaAttnCellId(r, sel_row, idx);
            if (c >= kv_slots) return AttnDispatchError.SelectedCellOutOfRange;
            cells[s] = c;
        }

        // Exact 4-slot dot products: each lane owns dims `{4l..4l+3, 128+4l..128+4l+3}`.
        var t_scores: [4]f32 = undefined;
        for (0..4) |s| {
            if (s >= rem) {
                t_scores[s] = -std.math.inf(f32);
                continue;
            }
            const k_row = k_cache[cells[s] * ATTN_KV_ROW_ELEMS + kv_head * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
            var lane_dots: [32]f32 = undefined;
            for (0..32) |lane| {
                const a0 = lane * 4;
                const b0 = 128 + lane * 4;
                var d = q_head[a0] * k_row[a0];
                d = @mulAdd(f32, q_head[a0 + 1], k_row[a0 + 1], d);
                d = @mulAdd(f32, q_head[a0 + 2], k_row[a0 + 2], d);
                d = @mulAdd(f32, q_head[a0 + 3], k_row[a0 + 3], d);
                d = @mulAdd(f32, q_head[b0], k_row[b0], d);
                d = @mulAdd(f32, q_head[b0 + 1], k_row[b0 + 1], d);
                d = @mulAdd(f32, q_head[b0 + 2], k_row[b0 + 2], d);
                d = @mulAdd(f32, q_head[b0 + 3], k_row[b0 + 3], d);
                lane_dots[lane] = d;
            }
            t_scores[s] = hwWaveSumXor(&lane_dots) * scale_log2e;
        }

        const m_new = hwMax3(hwMax3(m, t_scores[0], t_scores[1]), t_scores[2], t_scores[3]);
        const alpha = oracle.evalF32(.exp, m - m_new);
        const p0 = oracle.evalF32(.exp, t_scores[0] - m_new);
        const p1 = oracle.evalF32(.exp, t_scores[1] - m_new);
        const p2 = oracle.evalF32(.exp, t_scores[2] - m_new);
        const p3 = oracle.evalF32(.exp, t_scores[3] - m_new);

        l_acc = (((l_acc * alpha) + p0) + p1) + p2;
        l_acc = l_acc + p3;
        m = m_new;

        const v0 = v_cache[cells[0] * ATTN_KV_ROW_ELEMS + kv_head * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
        const v1 = v_cache[cells[1] * ATTN_KV_ROW_ELEMS + kv_head * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
        const v2 = v_cache[cells[2] * ATTN_KV_ROW_ELEMS + kv_head * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
        const v3 = v_cache[cells[3] * ATTN_KV_ROW_ELEMS + kv_head * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
        for (0..ATTN_HEAD_DIM) |d| {
            var acc = out_o[d] * alpha;
            acc = @mulAdd(f32, p0, v0[d], acc);
            acc = @mulAdd(f32, p1, v1[d], acc);
            acc = @mulAdd(f32, p2, v2[d], acc);
            acc = @mulAdd(f32, p3, v3[d], acc);
            out_o[d] = acc;
        }
    }
    return .{ .m = m, .l = l_acc };
}

pub fn validateAttnDispatch(
    pos0: u32,
    nrows: u32,
    q_len: usize,
    k_len: usize,
    v_len: usize,
    sel_len: usize,
    part_o_len: usize,
    part_ml_len: usize,
) AttnDispatchError!void {
    if (nrows == 0) return AttnDispatchError.ZeroRows;
    if (nrows > ATTN_MAX_ROWS_SPLIT) return AttnDispatchError.RowsOverflow;
    const last_r = std.math.add(u32, pos0, nrows - 1) catch return AttnDispatchError.PositionOverflow;
    const min_kv_slots = std.math.add(u32, last_r, 1) catch return AttnDispatchError.PositionOverflow;
    const n: usize = @intCast(nrows);
    if (q_len < n * ATTN_Q_ROW_ELEMS) return AttnDispatchError.QueryTooSmall;
    if (k_len < @as(usize, min_kv_slots) * ATTN_KV_ROW_ELEMS or v_len < @as(usize, min_kv_slots) * ATTN_KV_ROW_ELEMS) {
        return AttnDispatchError.KvCacheTooSmall;
    }
    if (sel_len < n * ROW_SEL_STRIDE_U32) return AttnDispatchError.SelTooSmall;
    if (part_o_len < n * ATTN_Q_HEADS * ATTN_MAX_CHUNKS * ATTN_HEAD_DIM) return AttnDispatchError.PartOTooSmall;
    if (part_ml_len < n * ATTN_Q_HEADS * ATTN_MAX_CHUNKS * 2) return AttnDispatchError.PartMlTooSmall;
}

/// Exact CPU reference for `k_qsa_attn` (split-K chunk partials).
pub fn qsaAttnRef(
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    sel: []const u32,
    part_o: []f32,
    part_ml: []f32,
    pos0: u32,
    nrows: u32,
    scale: f32,
    oracle: UnaryOracle,
) AttnDispatchError!void {
    try validateAttnDispatch(pos0, nrows, q.len, k_cache.len, v_cache.len, sel.len, part_o.len, part_ml.len);
    const scale_log2e = ATTN_LOG2E * scale;
    for (0..@as(usize, @intCast(nrows))) |row| {
        const r = pos0 + @as(u32, @intCast(row));
        const n_cells: usize = @intCast(attnRowCells(r));
        const n_chunks: usize = @intCast(attnRowChunks(r));
        const sel_row = sel[row * ROW_SEL_STRIDE_U32 ..][0..ROW_SEL_STRIDE_U32];

        for (0..ATTN_Q_HEADS) |h| {
            const g = h >> 3;
            const q_head = q[(row * ATTN_Q_HEADS + h) * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
            for (0..n_chunks) |chunk| {
                const start_idx = chunk * ATTN_CHUNK_CELLS;
                const cnt = @min(n_cells - start_idx, ATTN_CHUNK_CELLS);
                const idx = (row * ATTN_Q_HEADS + h) * ATTN_MAX_CHUNKS + chunk;
                const dst_o: *[ATTN_HEAD_DIM]f32 = part_o[idx * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
                const ml = try runAttnRange(q_head, k_cache, v_cache, g, r, sel_row, start_idx, cnt, scale_log2e, oracle, dst_o);
                part_ml[idx * 2 + 0] = ml.m;
                part_ml[idx * 2 + 1] = ml.l;
            }
        }
    }
}

pub fn validateCombineDispatch(
    pos0: u32,
    nrows: u32,
    out_len: usize,
    gate_len: usize,
    part_o_len: usize,
    part_ml_len: usize,
) AttnDispatchError!void {
    if (nrows == 0) return AttnDispatchError.ZeroRows;
    const last_r = std.math.add(u32, pos0, nrows - 1) catch return AttnDispatchError.PositionOverflow;
    _ = std.math.add(u32, last_r, 1) catch return AttnDispatchError.PositionOverflow;
    const n: usize = @intCast(nrows);
    if (out_len < n * ATTN_Q_ROW_ELEMS) return AttnDispatchError.OutTooSmall;
    if (gate_len < n * ATTN_Q_ROW_ELEMS) return AttnDispatchError.GateTooSmall;
    if (part_o_len < n * ATTN_Q_HEADS * ATTN_MAX_CHUNKS * ATTN_HEAD_DIM) return AttnDispatchError.PartOTooSmall;
    if (part_ml_len < n * ATTN_Q_HEADS * ATTN_MAX_CHUNKS * 2) return AttnDispatchError.PartMlTooSmall;
}

/// Exact CPU reference for `k_qsa_combine` (merges split-K chunk partials, normalizes by `L`,
/// and applies `* sigmoid(gate)`).
pub fn qsaCombineRef(
    out: []f32,
    gate: []const f32,
    part_o: []const f32,
    part_ml: []const f32,
    pos0: u32,
    nrows: u32,
    oracle: UnaryOracle,
) AttnDispatchError!void {
    try validateCombineDispatch(pos0, nrows, out.len, gate.len, part_o.len, part_ml.len);
    for (0..@as(usize, @intCast(nrows))) |row| {
        const r = pos0 + @as(u32, @intCast(row));
        const n_chunks: usize = @intCast(attnRowChunks(r));
        for (0..ATTN_Q_HEADS) |h| {
            const rh = row * ATTN_Q_HEADS + h;
            const ml_base = rh * ATTN_MAX_CHUNKS * 2;
            const o_base = rh * ATTN_MAX_CHUNKS * ATTN_HEAD_DIM;

            var m_lo: [32]f32 = undefined;
            var l_lo: [32]f32 = undefined;
            var m_hi: [32]f32 = undefined;
            var l_hi: [32]f32 = undefined;
            var lane_max: [32]f32 = undefined;

            for (0..32) |lane| {
                if (lane < n_chunks) {
                    m_lo[lane] = part_ml[ml_base + lane * 2 + 0];
                    l_lo[lane] = part_ml[ml_base + lane * 2 + 1];
                } else {
                    m_lo[lane] = -std.math.inf(f32);
                    l_lo[lane] = 0.0;
                }
                const c2 = lane + 32;
                if (c2 < n_chunks) {
                    m_hi[lane] = part_ml[ml_base + c2 * 2 + 0];
                    l_hi[lane] = part_ml[ml_base + c2 * 2 + 1];
                } else {
                    m_hi[lane] = -std.math.inf(f32);
                    l_hi[lane] = 0.0;
                }
                lane_max[lane] = @max(m_lo[lane], m_hi[lane]);
            }

            const global_m = hwWaveMaxXor(&lane_max);
            var w_all: [64]f32 = undefined;
            var lane_l: [32]f32 = undefined;
            for (0..32) |lane| {
                const w0 = oracle.evalF32(.exp, m_lo[lane] - global_m);
                const w1 = oracle.evalF32(.exp, m_hi[lane] - global_m);
                w_all[lane] = w0;
                w_all[lane + 32] = w1;
                lane_l[lane] = @mulAdd(f32, l_hi[lane], w1, l_lo[lane] * w0);
            }
            const global_l = hwWaveSumXor(&lane_l);
            const inv_l = oracle.evalF32(.rcp, global_l);

            var acc_o: [ATTN_HEAD_DIM]f32 = @splat(0.0);
            // Match `qsa_combine.s` batches of 8 (chunks 0..31 in 4 batches, then chunk 32 if n_chunks >= 33).
            const n_batches = (@min(n_chunks, 32) + 7) / 8;
            for (0..n_batches) |bi| {
                for (0..8) |sub| {
                    const c = bi * 8 + sub;
                    const src_c = if (c < n_chunks) c else 0;
                    const src_o = part_o[o_base + src_c * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
                    const w = w_all[c];
                    for (0..ATTN_HEAD_DIM) |d| {
                        acc_o[d] = @mulAdd(f32, w, src_o[d], acc_o[d]);
                    }
                }
            }
            if (n_chunks > 32) {
                const src_o = part_o[o_base + 32 * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
                const w = w_all[32];
                for (0..ATTN_HEAD_DIM) |d| {
                    acc_o[d] = @mulAdd(f32, w, src_o[d], acc_o[d]);
                }
            }

            const g_row = gate[rh * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
            const out_row = out[rh * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
            for (0..ATTN_HEAD_DIM) |d| {
                const norm_o = acc_o[d] * inv_l;
                const sig = oracle.evalF32(.rcp, 1.0 + oracle.evalF32(.exp, ATTN_NLOG2E * g_row[d]));
                out_row[d] = norm_o * sig;
            }
        }
    }
}

pub fn validateAttnPfDispatch(
    pos0: u32,
    nrows: u32,
    out_len: usize,
    q_len: usize,
    k_len: usize,
    v_len: usize,
    gate_len: usize,
    sel_len: usize,
) AttnDispatchError!void {
    if (nrows == 0) return AttnDispatchError.ZeroRows;
    const last_r = std.math.add(u32, pos0, nrows - 1) catch return AttnDispatchError.PositionOverflow;
    const min_kv_slots = std.math.add(u32, last_r, 1) catch return AttnDispatchError.PositionOverflow;
    const n: usize = @intCast(nrows);
    if (out_len < n * ATTN_Q_ROW_ELEMS) return AttnDispatchError.OutTooSmall;
    if (q_len < n * ATTN_Q_ROW_ELEMS) return AttnDispatchError.QueryTooSmall;
    if (k_len < @as(usize, min_kv_slots) * ATTN_KV_ROW_ELEMS or v_len < @as(usize, min_kv_slots) * ATTN_KV_ROW_ELEMS) {
        return AttnDispatchError.KvCacheTooSmall;
    }
    if (gate_len < n * ATTN_Q_ROW_ELEMS) return AttnDispatchError.GateTooSmall;
    if (sel_len < n * ROW_SEL_STRIDE_U32) return AttnDispatchError.SelTooSmall;
}

/// Exact CPU reference for `k_qsa_attn_pf` (single-pass prefill QSA over all kept cells +
/// fused `(O / l) * sigmoid(gate)` epilogue).
pub fn qsaAttnPfRef(
    out: []f32,
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    gate: []const f32,
    sel: []const u32,
    pos0: u32,
    nrows: u32,
    scale: f32,
    oracle: UnaryOracle,
) AttnDispatchError!void {
    try validateAttnPfDispatch(pos0, nrows, out.len, q.len, k_cache.len, v_cache.len, gate.len, sel.len);
    const scale_log2e = ATTN_LOG2E * scale;
    for (0..@as(usize, @intCast(nrows))) |row| {
        const r = pos0 + @as(u32, @intCast(row));
        const n_cells: usize = @intCast(attnRowCells(r));
        const sel_row = sel[row * ROW_SEL_STRIDE_U32 ..][0..ROW_SEL_STRIDE_U32];

        for (0..ATTN_Q_HEADS) |h| {
            const g = h >> 3;
            const rh = row * ATTN_Q_HEADS + h;
            const q_head = q[rh * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
            const g_row = gate[rh * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
            const out_row = out[rh * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
            var o_acc: [ATTN_HEAD_DIM]f32 = undefined;
            const ml = try runAttnRange(q_head, k_cache, v_cache, g, r, sel_row, 0, n_cells, scale_log2e, oracle, &o_acc);
            const inv_l = oracle.evalF32(.rcp, ml.l);
            for (0..ATTN_HEAD_DIM) |d| {
                const norm_o = o_acc[d] * inv_l;
                const sig = oracle.evalF32(.rcp, 1.0 + oracle.evalF32(.exp, ATTN_NLOG2E * g_row[d]));
                out_row[d] = norm_o * sig;
            }
        }
    }
}

// ── Tests: Manifest, Provenance, Modes 0/1/2, Float Edge Cases, Planted Mutants ──

test "quickgroup-rdna-attn: manifests, dual-chip contracts (gfx1151 + gfx1201), and provenance verify + tampered mutants" {
    const a = std.testing.allocator;

    try std.testing.expectEqualStrings("gfx1151", QSA_TOPK_GFX1151_CONTRACT.chip);
    try std.testing.expectEqualStrings("k_qsa_topk", QSA_TOPK_GFX1151_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 17920), QSA_TOPK_GFX1151_CONTRACT.lds_bytes);
    try std.testing.expectEqual(@as(u32, 32), QSA_TOPK_GFX1151_CONTRACT.kernarg_bytes);
    try std.testing.expectEqual(@as(u32, 80), QSA_TOPK_GFX1151_CONTRACT.vgpr_count);
    try std.testing.expectEqual(@as(u32, 32), QSA_TOPK_GFX1151_CONTRACT.wave_size);

    try std.testing.expectEqualStrings("gfx1201", QSA_TOPK_GFX1201_CONTRACT.chip);
    try std.testing.expectEqualStrings("k_qsa_topk", QSA_TOPK_GFX1201_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 17920), QSA_TOPK_GFX1201_CONTRACT.lds_bytes);
    try std.testing.expectEqual(@as(u32, 32), QSA_TOPK_GFX1201_CONTRACT.kernarg_bytes);
    try std.testing.expectEqual(@as(u32, 80), QSA_TOPK_GFX1201_CONTRACT.vgpr_count);
    try std.testing.expectEqual(@as(u32, 32), QSA_TOPK_GFX1201_CONTRACT.wave_size);

    try std.testing.expectEqualStrings("gfx1151", QSA_SCORE_GFX1151_CONTRACT.chip);
    try std.testing.expectEqualStrings("k_qsa_score", QSA_SCORE_GFX1151_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 0), QSA_SCORE_GFX1151_CONTRACT.lds_bytes);
    try std.testing.expectEqual(@as(u32, 40), QSA_SCORE_GFX1151_CONTRACT.kernarg_bytes);
    try std.testing.expectEqual(@as(u32, 73), QSA_SCORE_GFX1151_CONTRACT.vgpr_count);
    try std.testing.expectEqual(@as(u32, 32), QSA_SCORE_GFX1151_CONTRACT.wave_size);

    try std.testing.expectEqualStrings("gfx1201", QSA_SCORE_GFX1201_CONTRACT.chip);
    try std.testing.expectEqualStrings("k_qsa_score", QSA_SCORE_GFX1201_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 0), QSA_SCORE_GFX1201_CONTRACT.lds_bytes);
    try std.testing.expectEqual(@as(u32, 40), QSA_SCORE_GFX1201_CONTRACT.kernarg_bytes);
    try std.testing.expectEqual(@as(u32, 73), QSA_SCORE_GFX1201_CONTRACT.vgpr_count);
    try std.testing.expectEqual(@as(u32, 32), QSA_SCORE_GFX1201_CONTRACT.wave_size);

    for ([_]struct { chip: []const u8, entry: []const u8, ka: u32, c: hsaco.AsmKernelContract }{
        .{ .chip = "gfx1151", .entry = "k_qsa_attn", .ka = 64, .c = QSA_ATTN_GFX1151_CONTRACT },
        .{ .chip = "gfx1201", .entry = "k_qsa_attn", .ka = 64, .c = QSA_ATTN_GFX1201_CONTRACT },
        .{ .chip = "gfx1151", .entry = "k_qsa_combine", .ka = 40, .c = QSA_COMBINE_GFX1151_CONTRACT },
        .{ .chip = "gfx1201", .entry = "k_qsa_combine", .ka = 40, .c = QSA_COMBINE_GFX1201_CONTRACT },
        .{ .chip = "gfx1151", .entry = "k_qsa_attn_pf", .ka = 64, .c = QSA_ATTN_PF_GFX1151_CONTRACT },
        .{ .chip = "gfx1201", .entry = "k_qsa_attn_pf", .ka = 64, .c = QSA_ATTN_PF_GFX1201_CONTRACT },
    }) |tc| {
        try std.testing.expectEqualStrings(tc.chip, tc.c.chip);
        try std.testing.expectEqualStrings(tc.entry, tc.c.entry);
        try std.testing.expectEqual(@as(u32, 0), tc.c.lds_bytes);
        try std.testing.expectEqual(tc.ka, tc.c.kernarg_bytes);
        try std.testing.expectEqual(@as(u32, 96), tc.c.vgpr_count);
        try std.testing.expectEqual(@as(u32, 32), tc.c.wave_size);
    }

    // Verify backends.tsv declarations for all 16 units across both chips.
    for ([_][]const u8{
        "kernels/gfx1151/qsa_topk.s",
        "kernels/gfx1201/qsa_topk.s",
        "kernels/gfx1151/qsa_score.s",
        "kernels/gfx1201/qsa_score.s",
        "kernels/gfx1151/qsa_attn.s",
        "kernels/gfx1201/qsa_attn.s",
        "kernels/gfx1151/qsa_combine.s",
        "kernels/gfx1201/qsa_combine.s",
        "kernels/gfx1151/qsa_attn_pf.s",
        "kernels/gfx1201/qsa_attn_pf.s",
        "kernels/gfx1151/pf_qsa_fattn_kv16.s",
        "kernels/gfx1151/qsa_qk_rope_kv16.s",
        "kernels/gfx1151/qsa_attn_kv16.s",
        "kernels/gfx1201/qsa_qk_rope_kv16.s",
        "kernels/gfx1201/qsa_attn_kv16.s",
        "kernels/gfx1201/qsa_attn_pf_kv16.s",
        "kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s",
        "kernels/gfx1151/k_qsa_combine_q8.s",
        "kernels/gfx1151/k_qsa_iprep.s",
    }) |rel| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, rel),
        );
    }

    try std.testing.expectEqualStrings("pf_qsa_fattn_kv16", PF_QSA_FATTN_KV16_GFX1151_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 18960), PF_QSA_FATTN_KV16_GFX1151_CONTRACT.lds_bytes);
    try std.testing.expectEqualStrings("k_qsa_qk_rope_kv16", QSA_QK_ROPE_KV16_GFX1201_CONTRACT.entry);
    try std.testing.expectEqual(@as(u32, 64), QSA_ATTN_KV16_GFX1151_CONTRACT.vgpr_count);
    try std.testing.expectEqual(@as(u32, 64), QSA_ATTN_PF_KV16_GFX1201_CONTRACT.vgpr_count);

    const blobs = [_]hsaco.ProvenanceBlob{
        .{ .local_path = "kernels/gfx1151/qsa_topk.s", .bytes = QSA_TOPK_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_topk.s", .bytes = QSA_TOPK_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/qsa_score.s", .bytes = QSA_SCORE_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_score.s", .bytes = QSA_SCORE_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/qsa_attn.s", .bytes = QSA_ATTN_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_attn.s", .bytes = QSA_ATTN_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/qsa_combine.s", .bytes = QSA_COMBINE_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_combine.s", .bytes = QSA_COMBINE_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/qsa_attn_pf.s", .bytes = QSA_ATTN_PF_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_attn_pf.s", .bytes = QSA_ATTN_PF_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/pf_qsa_fattn_kv16.s", .bytes = PF_QSA_FATTN_KV16_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/qsa_qk_rope_kv16.s", .bytes = QSA_QK_ROPE_KV16_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/qsa_attn_kv16.s", .bytes = QSA_ATTN_KV16_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_qk_rope_kv16.s", .bytes = QSA_QK_ROPE_KV16_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_attn_kv16.s", .bytes = QSA_ATTN_KV16_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_attn_pf_kv16.s", .bytes = QSA_ATTN_PF_KV16_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/k_qsa_attn_pf_i8_kv16.s", .bytes = K_QSA_ATTN_PF_I8_KV16_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/k_qsa_combine_q8.s", .bytes = K_QSA_COMBINE_Q8_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/k_qsa_iprep.s", .bytes = K_QSA_IPREP_GFX1151_ASM },
    };
    const pins = [_]hsaco.ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_PR104 },
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_63FD4BB },
    };

    // Positive provenance check.
    try hsaco.verifyProvenanceTsv(&blobs, &pins, PROVENANCE_MANIFEST);

    // Red-first tampered byte mutant on each embedded assembly blob must fail closed.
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

    // Unpinned commit SHA must fail closed.
    try std.testing.expectError(
        hsaco.ProvenanceError.UnknownProvenancePin,
        hsaco.verifyProvenanceTsv(&blobs, &.{
            .{ .source_repo = "ROCm/plasm", .commit_sha = "0000000000000000000000000000000000000000" },
        }, PROVENANCE_MANIFEST),
    );
}

/// Independent sort oracle for mode 2 (`ncols > 1024`) verifying radix selection against
/// direct sort by `(okey(val) DESC, col ASC)`.
fn mode2SortOracle(
    a: std.mem.Allocator,
    scores: []const f32,
    nv: u32,
    out_ids: []u32,
) !struct { n_live: u32, threshold: u32 } {
    const Pair = struct { key: u32, col: u32 };
    const pairs = try a.alloc(Pair, nv);
    defer a.free(pairs);
    for (0..nv) |c| {
        pairs[c] = .{ .key = okey(scores[c]), .col = @intCast(c) };
    }
    std.mem.sort(Pair, pairs, {}, struct {
        fn lessThan(_: void, lhs: Pair, rhs: Pair) bool {
            if (lhs.key != rhs.key) return lhs.key > rhs.key;
            return lhs.col < rhs.col;
        }
    }.lessThan);
    const take: usize = @min(@as(usize, nv), TOPK);
    const threshold = pairs[take - 1].key;
    for (0..take) |i| out_ids[i] = pairs[i].col;
    std.mem.sort(u32, out_ids[0..take], {}, std.sort.asc(u32));
    return .{ .n_live = @intCast(take), .threshold = threshold };
}

test "quickgroup-rdna-attn: qsaTopkRef mode 0 (dense), mode 1 (bitonic), mode 2 (radix) with ties, -0/+0, NaN, +/-inf, mutants" {
    const a = std.testing.allocator;
    const fbits = struct {
        fn f(bits: u32) f32 {
            return @bitCast(bits);
        }
    };
    const pos_zero = fbits.f(0x0000_0000);
    const neg_zero = fbits.f(0x8000_0000);
    const pos_sub = fbits.f(0x0000_0001);
    const neg_sub = fbits.f(0x8000_0001);
    const pos_inf = fbits.f(0x7f80_0000);
    const neg_inf = fbits.f(0xff80_0000);
    const pos_qnan = fbits.f(0x7fc0_0001);
    const neg_qnan = fbits.f(0xffc0_0001);
    const pos_snan = fbits.f(0x7f80_0001);

    // 0. Exact `okey` ordering across every IEEE-754 class:
    //    -NaN < -inf < -1.0 < -sub < -0.0 < +0.0 < +sub < +1.0 < +inf < +NaN.
    try std.testing.expect(okey(neg_qnan) < okey(neg_inf));
    try std.testing.expect(okey(neg_inf) < okey(-1.0));
    try std.testing.expect(okey(-1.0) < okey(neg_sub));
    try std.testing.expect(okey(neg_sub) < okey(neg_zero));
    try std.testing.expect(okey(neg_zero) < okey(pos_zero));
    try std.testing.expectEqual(@as(u32, 0x7fff_ffff), okey(neg_zero));
    try std.testing.expectEqual(@as(u32, 0x8000_0000), okey(pos_zero));
    try std.testing.expect(okey(pos_zero) < okey(pos_sub));
    try std.testing.expect(okey(pos_sub) < okey(1.0));
    try std.testing.expect(okey(1.0) < okey(pos_inf));
    try std.testing.expect(okey(pos_inf) < okey(pos_snan));
    try std.testing.expect(okey(pos_snan) < okey(pos_qnan));

    // 1. Mode 0 (dense, nv <= 512): writes header only, leaves slots [4..1023] untouched.
    {
        const ncols: u32 = 600;
        const stride: u32 = 608;
        const scores = try a.alloc(f32, 2 * stride);
        defer a.free(scores);
        @memset(scores, 1.0);
        const sel = try a.alloc(u32, 2 * ROW_SEL_STRIDE_U32);
        defer a.free(sel);
        @memset(sel, 0xCAFE_BABE);

        // pos0 = 2046 -> row 0: nv = (2046+1)>>2 = 511 (mode 0); row 1: nv = (2047+1)>>2 = 512 (mode 0).
        try qsaTopkRef(scores, sel, 2046, 2, stride, ncols);
        try std.testing.expectEqualSlices(u32, &[_]u32{ 511, 511, 0, 0 }, sel[0..4]);
        try std.testing.expectEqual(@as(u32, 0xCAFE_BABE), sel[4]);
        try std.testing.expectEqualSlices(u32, &[_]u32{ 512, 512, 0, 0 }, sel[ROW_SEL_STRIDE_U32 .. ROW_SEL_STRIDE_U32 + 4]);
        try std.testing.expectEqual(@as(u32, 0xCAFE_BABE), sel[ROW_SEL_STRIDE_U32 + 4]);
    }

    // 2. Mode 1 (bitonic, nv > 512 && ncols <= 1024):
    //    Multi-row crossing mode 0 (nv=512) -> mode 1 (nv=513), plus ties, -0/+0, NaN, +/-inf.
    {
        const ncols: u32 = 768;
        const stride: u32 = 768;
        const scores = try a.alloc(f32, 2 * stride);
        defer a.free(scores);
        @memset(scores, -10.0);
        const sel = try a.alloc(u32, 2 * ROW_SEL_STRIDE_U32);
        defer a.free(sel);
        @memset(sel, 0);

        // Row 1 (pos0 = 2050 -> row 0 nv=(2050+1)>>2=512 mode 0, row 1 nv=(2051+1)>>2=513 mode 1):
        // Put 511 distinct positive values at cols 2..512, and test special values at cols 0, 1:
        // col 0 = -0.0, col 1 = +0.0 (tie in f32), col 2 = +inf, col 3 = -inf, col 4 = pos_qnan.
        const r1 = scores[stride..][0..stride];
        for (0..513) |c| r1[c] = @as(f32, @floatFromInt(c)) * 0.01 + 1.0;
        r1[0] = neg_zero;
        r1[1] = pos_zero;
        r1[2] = pos_inf;
        r1[3] = neg_inf;
        r1[4] = pos_qnan;
        r1[5] = neg_sub;
        r1[6] = pos_sub;

        try qsaTopkRef(scores, sel, 2050, 2, stride, ncols);
        // Row 0: mode 0
        try std.testing.expectEqual(@as(u32, 0), sel[2]);
        // Row 1: mode 1, exact differential check against independent sort oracle (`mode2SortOracle`)
        // on all 512 selected column IDs (nv = 513, +inf col 2 included, -inf col 3 excluded).
        const o1 = sel[ROW_SEL_STRIDE_U32..][0..ROW_SEL_STRIDE_U32];
        var m1_oracle_ids: [TOPK]u32 = undefined;
        const m1_oracle = try mode2SortOracle(a, scores[stride .. stride + 513], 513, &m1_oracle_ids);
        try std.testing.expectEqual(m1_oracle.n_live, o1[0]);
        try std.testing.expectEqual(@as(u32, 513), o1[1]);
        try std.testing.expectEqual(@as(u32, 1), o1[2]);
        try std.testing.expectEqual(@as(u32, 0), o1[3]);
        try std.testing.expectEqualSlices(u32, &m1_oracle_ids, o1[4 .. 4 + TOPK]);

        // Mode 1 all-tied row (all 600 cols = 1.0, ncols = 600, nv = 600) must pick exact lowest cols 0..511.
        const s_tie = try a.alloc(f32, 608);
        defer a.free(s_tie);
        @memset(s_tie, 1.0);
        try qsaTopkRef(s_tie, sel[0..ROW_SEL_STRIDE_U32], 600 * 4 - 1, 1, 608, 600);
        try std.testing.expectEqual(@as(u32, 512), sel[0]);
        try std.testing.expectEqual(@as(u32, 1), sel[2]);
        for (0..512) |i| try std.testing.expectEqual(@as(u32, @intCast(i)), sel[4 + i]);

        // Mode 1 mixed higher + tied-at-cutoff scores (nv = 513, 600, 1024):
        // Higher scores interleaved with exact 0.0 / 1.5 ties force bitonic swaps across
        // tied columns; lowest index MUST win ties (matching mode 2 radix and Metal O9).
        var m1_prng = std.Random.DefaultPrng.init(0x5153_4154_4F50_4B31);
        const m1_rng = m1_prng.random();
        for ([_]struct { nv: u32, ncols: u32 }{
            .{ .nv = 513, .ncols = 513 },
            .{ .nv = 513, .ncols = 768 },
            .{ .nv = 600, .ncols = 600 },
            .{ .nv = 1024, .ncols = 1024 },
        }) |tc| {
            const st = ((tc.ncols + 63) / 64) * 64;
            const s_mix = try a.alloc(f32, st);
            defer a.free(s_mix);
            @memset(s_mix, -10.0);
            for (0..tc.nv) |c| {
                const u = m1_rng.float(f32);
                s_mix[c] = if (u < 0.35) 0.0 else if (u < 0.55) 1.5 else m1_rng.float(f32) * 10.0;
            }
            try qsaTopkRef(s_mix, sel[0..ROW_SEL_STRIDE_U32], tc.nv * 4 - 1, 1, st, tc.ncols);
            var m1_tie_oracle: [TOPK]u32 = undefined;
            const m1_tie_ref = try mode2SortOracle(a, s_mix[0..tc.nv], tc.nv, &m1_tie_oracle);
            try std.testing.expectEqual(m1_tie_ref.n_live, sel[0]);
            try std.testing.expectEqual(@as(u32, 1), sel[2]);
            try std.testing.expectEqualSlices(u32, &m1_tie_oracle, sel[4 .. 4 + TOPK]);
        }
    }

    // 3. Mode 2 (radix, nv > 512 && ncols > 1024):
    //    Differential cross-check against `mode2SortOracle` across ties, -0/+0, NaN, +/-inf, subnormals,
    //    all-equal, and large nv = 2051 (non-multiple of 4).
    {
        const specials = [_]f32{
            neg_qnan, neg_inf, -100.0, -1.0, neg_sub, neg_zero, pos_zero, pos_sub, 1.0, 2.5, 2.5, pos_inf, pos_snan, pos_qnan,
        };
        var prng = std.Random.DefaultPrng.init(0x5153_5153_4154_504b);
        const rng = prng.random();

        for ([_]struct { nv: u32, ncols: u32, kind: enum { random_specials, signed_zero_tie, exact_boundary, bin1_low_byte } }{
            .{ .nv = 513, .ncols = 1025, .kind = .random_specials },
            .{ .nv = 1025, .ncols = 1025, .kind = .signed_zero_tie },
            .{ .nv = 1026, .ncols = 1026, .kind = .exact_boundary },
            .{ .nv = 1027, .ncols = 1027, .kind = .bin1_low_byte },
            .{ .nv = 2051, .ncols = 2051, .kind = .random_specials },
        }) |tc| {
            const stride: u32 = @intCast(requiredRowStride(tc.nv));
            const scores = try a.alloc(f32, stride);
            defer a.free(scores);
            @memset(scores, 0.0);
            switch (tc.kind) {
                .random_specials => {
                    for (0..tc.nv) |c| {
                        scores[c] = specials[rng.intRangeLessThan(usize, 0, specials.len)];
                    }
                },
                .signed_zero_tie => {
                    // Force exact -0.0 vs +0.0 boundary and exact tie at the 512 cutoff.
                    for (0..tc.nv) |c| {
                        if (c < 200) {
                            scores[c] = pos_zero; // 200 x +0.0
                        } else if (c < 800) {
                            scores[c] = neg_zero; // 600 x -0.0 (cutoff sits inside -0.0; lowest 312 cols win!)
                        } else {
                            scores[c] = neg_sub;
                        }
                    }
                },
                .exact_boundary => {
                    // Exactly 512 keys in upper bin (2.0, top byte 0xc0) and rest in lower bin (1.0, 0xbf):
                    // exercises exact `acc == rank` stop condition (`acc >= rank` vs `acc > rank`).
                    for (0..tc.nv) |c| {
                        scores[c] = if (c < TOPK) 2.0 else 1.0;
                    }
                },
                .bin1_low_byte => {
                    // Keys differ only in low byte (`0x01` vs `0x00`), with 600 keys at `0x01`:
                    // exercises radix pass choosing `bin == 1` (`bin >= 1` vs `bin >= 2`).
                    const one_ulp_above_one: f32 = @bitCast(@as(u32, 0x3f80_0001));
                    for (0..tc.nv) |c| {
                        scores[c] = if (c < 600) one_ulp_above_one else 1.0;
                    }
                },
            }

            const sel = try a.alloc(u32, ROW_SEL_STRIDE_U32);
            defer a.free(sel);
            try qsaTopkRef(scores, sel, tc.nv * 4 - 1, 1, stride, tc.ncols);

            var oracle_ids: [TOPK]u32 = undefined;
            const oracle = try mode2SortOracle(a, scores, tc.nv, &oracle_ids);
            try std.testing.expectEqual(oracle.n_live, sel[0]);
            try std.testing.expectEqual(tc.nv, sel[1]);
            try std.testing.expectEqual(@as(u32, 2), sel[2]);
            try std.testing.expectEqual(oracle.threshold, sel[3]);
            try std.testing.expectEqualSlices(u32, &oracle_ids, sel[4 .. 4 + TOPK]);

            if (tc.kind == .signed_zero_tie) {
                // Verify +0.0 strictly beat -0.0 in OKEY and lowest 312 columns of -0.0 won (cols 0..511).
                try std.testing.expectEqual(okey(neg_zero), sel[3]);
                for (0..512) |i| try std.testing.expectEqual(@as(u32, @intCast(i)), sel[4 + i]);
            }
        }
    }

    // 4. Exhaustive `okey` total-order lattice across IEEE-754 specials matching hardware `OKEY`:
    //    `-qNaN < -inf (0x007fffff) < ... < -0.0 (0x7fffffff) < +0.0 (0x80000000) < ... < +inf (0xff800000) < +sNaN < +qNaN`.
    {
        try std.testing.expectEqual(@as(u32, 0x007f_ffff), okey(neg_inf));
        try std.testing.expectEqual(@as(u32, 0x7fff_ffff), okey(neg_zero));
        try std.testing.expectEqual(@as(u32, 0x8000_0000), okey(pos_zero));
        try std.testing.expectEqual(@as(u32, 0xff80_0000), okey(pos_inf));
        const ordered = [_]f32{
            neg_qnan, neg_inf, -100.0, -2.0, -1.0, neg_sub, neg_zero, pos_zero, pos_sub, 1.0, 2.0, 100.0, pos_inf, pos_snan, pos_qnan,
        };
        for (1..ordered.len) |i| {
            try std.testing.expect(okey(ordered[i - 1]) < okey(ordered[i]));
        }
    }
}

test "quickgroup-rdna-attn: validateDispatch rejects invalid shapes, overflow, and short buffers" {
    try std.testing.expectError(DispatchError.ZeroRows, validateDispatch(0, 0, 16, 16, 16, 1024));
    try std.testing.expectError(DispatchError.ZeroCols, validateDispatch(0, 1, 16, 0, 16, 1024));
    try std.testing.expectError(DispatchError.PositionOverflow, validateDispatch(std.math.maxInt(u32), 1, 16, 16, 16, 1024));
    try std.testing.expectError(DispatchError.VisibleExceedsCols, validateDispatch(100, 1, 32, 10, 32, 1024));
    try std.testing.expectError(
        DispatchError.VisibleExceedsHistogramLimit,
        validateDispatch((MAX_VISIBLE_BLOCKS + 1) * 4, 1, MAX_VISIBLE_BLOCKS + 4, MAX_VISIBLE_BLOCKS + 4, 1, 1024),
    );
    // nv = 5 -> requiredRowStride(5) = 8; stride = 5 must fail closed.
    try std.testing.expectError(DispatchError.StrideTooSmall, validateDispatch(19, 1, 5, 10, 10, 1024));
    try std.testing.expectError(DispatchError.ScoresTooSmall, validateDispatch(19, 2, 8, 10, 15, 2048));
    try std.testing.expectError(DispatchError.OutputTooSmall, validateDispatch(19, 2, 8, 10, 16, 2047));
    try std.testing.expectError(DispatchError.RowOffsetOverflow, validateDispatch(0, 1_048_577, 300_000, 300_000, std.math.maxInt(usize), std.math.maxInt(usize)));
    // Valid boundary passes.
    try validateDispatch(19, 2, 8, 10, 16, 2048);
}

/// Independent `f64` oracle matching `ref_select.py:score_ref` (returns `(score64, bound64)`).
fn scoreOracleF64(q_row: []const f32, k_row: []const f16) struct { val: f64, bound: f64 } {
    const u: f64 = 1.0 / @as(f64, 1 << 24);
    const scale: f64 = @floatCast(SCORE_IDX_SCALE);
    var s: f64 = 0.0;
    var e: f64 = 0.0;
    for (0..SCORE_HEADS) |h| {
        const qh = q_row[h * SCORE_HEAD_DIM ..][0..SCORE_HEAD_DIM];
        var d_sum: f64 = 0.0;
        var abs_sum: f64 = 0.0;
        for (0..SCORE_HEAD_DIM) |d| {
            const p: f64 = @as(f64, qh[d]) * @as(f64, @floatCast(k_row[d]));
            d_sum += p;
            abs_sum += @abs(p);
        }
        if (d_sum > 0.0) s += d_sum * scale;
        e += 130.0 * u * abs_sum * scale;
    }
    return .{ .val = s, .bound = e + 8.0 * u * s + 1.0e-30 };
}

test "quickgroup-rdna-attn: qsaScoreRef exact edges, masking, untouched tail, +0 sign, and f64 oracle cross-check" {
    const a = std.testing.allocator;
    const neg_inf_bits: u32 = 0xff80_0000;
    const canary_bits: u32 = 0x7fc0_4321;
    const canary_f32: f32 = @bitCast(canary_bits);

    // 1. Edge cases: nv_b == 0 (pos0=0, r=0..2 -> all -inf), mixed nv_b crossing boundary (pos0=13, nrows=4 ->
    //    r=13,14,15,16 => nv_b=3,3,4,4), all-negative dot -> exact +0.0 (never -0.0!), all-zero key -> +0.0,
    //    NaN key/query -> +0.0 (hwMaxZeroF32), f16 subnormals + f16 max, untouched tail columns nv_max..stride-1.
    {
        const nrows: u32 = 4;
        const nv_max: u32 = 6;
        const stride: u32 = 10;
        const pos0: u32 = 13; // r = 13..16 -> nv_b = 3, 3, 4, 4 (blocks 3..5 masked on rows 0..1; 4..5 masked on rows 2..3)
        const iq = try a.alloc(f32, nrows * SCORE_Q_ROW_ELEMS);
        defer a.free(iq);
        const ip = try a.alloc(f16, nv_max * SCORE_HEAD_DIM);
        defer a.free(ip);
        const scores = try a.alloc(f32, nrows * stride);
        defer a.free(scores);
        @memset(iq, 0.0);
        @memset(ip, @as(f16, 0.0));
        @memset(scores, canary_f32);

        // Row 0: positive query +1.0 on all heads/dims
        for (0..SCORE_Q_ROW_ELEMS) |i| iq[i] = 1.0;
        // Row 1: negative query -0.5 on head 0..1, +0.25 on head 2..3
        for (0..2 * SCORE_HEAD_DIM) |i| iq[SCORE_Q_ROW_ELEMS + i] = -0.5;
        for (2 * SCORE_HEAD_DIM..SCORE_Q_ROW_ELEMS) |i| iq[SCORE_Q_ROW_ELEMS + i] = 0.25;
        // Row 2: negative query -1.0 everywhere (dot with positive key is negative -> ReLU must yield +0.0)
        for (0..SCORE_Q_ROW_ELEMS) |i| iq[2 * SCORE_Q_ROW_ELEMS + i] = -1.0;
        // Row 3: alternating +/-1.0
        for (0..SCORE_Q_ROW_ELEMS) |i| iq[3 * SCORE_Q_ROW_ELEMS + i] = if ((i & 1) == 0) 1.0 else -1.0;

        // Block 0: all-negative key (-1.0) -> row 0 dot = -128 -> ReLU = +0.0 (never -0.0)
        for (0..SCORE_HEAD_DIM) |d| ip[0 * SCORE_HEAD_DIM + d] = @as(f16, -1.0);
        // Block 1: all-zero key (-0.0f16) -> exact +0.0 score on all visible rows
        for (0..SCORE_HEAD_DIM) |d| ip[1 * SCORE_HEAD_DIM + d] = @bitCast(@as(u16, 0x8000));
        // Block 2: subnormal + positive f16 mix
        ip[2 * SCORE_HEAD_DIM + 0] = @bitCast(@as(u16, 0x0001)); // +min f16 subnormal (2^-24)
        ip[2 * SCORE_HEAD_DIM + 1] = @bitCast(@as(u16, 0x8001)); // -min f16 subnormal
        ip[2 * SCORE_HEAD_DIM + 2] = @as(f16, 2.0);
        // Block 3: NaN in dim 0 (visible on rows 2, 3; masked on rows 0, 1) -> hwMaxZeroF32 maps NaN -> +0.0
        ip[3 * SCORE_HEAD_DIM + 0] = @bitCast(@as(u16, 0x7e00)); // +qNaN f16

        try qsaScoreRef(iq, ip, scores, pos0, nrows, stride, nv_max);

        for (0..nrows) |b| {
            const nv_b = try visibleBlocks(pos0, @intCast(b));
            const row = scores[b * stride ..][0..stride];
            // Masked columns nv_b..nv_max must be exact -inf (0xff80_0000).
            for (nv_b..nv_max) |c| {
                try std.testing.expectEqual(neg_inf_bits, @as(u32, @bitCast(row[c])));
            }
            // Untouched tail nv_max..stride must keep exact canary bits.
            for (nv_max..stride) |c| {
                try std.testing.expectEqual(canary_bits, @as(u32, @bitCast(row[c])));
            }
        }

        // Row 0 block 0 (all-negative dot): exact +0.0 (bit pattern 0x0000_0000, NOT 0x8000_0000).
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[0 * stride + 0])));
        // Row 0 block 1 (-0.0 key): exact +0.0.
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[0 * stride + 1])));
        // Row 3 block 3 (NaN key): exact +0.0 via hwMaxZeroF32.
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(scores[3 * stride + 3])));
        // Row 0 block 2: dot per head = +2.0 (subnormals cancel), 4 heads -> 4 * fma(2.0, scale, ...).
        const r0b2_ora = scoreOracleF64(iq[0..SCORE_Q_ROW_ELEMS], ip[2 * SCORE_HEAD_DIM ..][0..SCORE_HEAD_DIM]);
        try std.testing.expect(@abs(@as(f64, scores[0 * stride + 2]) - r0b2_ora.val) <= r0b2_ora.bound);

        // pos0=0, nrows=3 (r=0,1,2 -> nv_b=0 for all 3 rows): every written column 0..nv_max is -inf.
        @memset(scores, canary_f32);
        try qsaScoreRef(iq, ip, scores, 0, 3, stride, nv_max);
        for (0..3) |b| {
            for (0..nv_max) |c| {
                try std.testing.expectEqual(neg_inf_bits, @as(u32, @bitCast(scores[b * stride + c])));
            }
            for (nv_max..stride) |c| {
                try std.testing.expectEqual(canary_bits, @as(u32, @bitCast(scores[b * stride + c])));
            }
        }
    }

    // 2. Differential cross-check against independent f64 oracle (`ref_select.py:score_ref`) on
    //    seeded multi-row non-multiple-of-128 block grid (`nv_max = 1025`, `nrows = 4`, tie + random mix).
    {
        const nrows: u32 = 4;
        const nv_max: u32 = 1025;
        const stride: u32 = 1088;
        const pos0: u32 = 4 * nv_max - nrows; // mixes nv = 1024 and nv = 1025
        const iq = try a.alloc(f32, nrows * SCORE_Q_ROW_ELEMS);
        defer a.free(iq);
        const ip = try a.alloc(f16, nv_max * SCORE_HEAD_DIM);
        defer a.free(ip);
        const scores = try a.alloc(f32, nrows * stride);
        defer a.free(scores);
        @memset(scores, canary_f32);

        var prng = std.Random.DefaultPrng.init(0x5153_4153_434f_5245);
        const rng = prng.random();
        for (iq) |*q| q.* = (rng.float(f32) * 2.0) - 1.0;
        for (0..nv_max) |c| {
            const is_zero_tie = (c % 5) == 0;
            for (0..SCORE_HEAD_DIM) |d| {
                ip[c * SCORE_HEAD_DIM + d] = if (is_zero_tie)
                    @as(f16, 0.0)
                else
                    @as(f16, @floatCast((rng.float(f32) * 2.0) - 1.0));
            }
        }

        try qsaScoreRef(iq, ip, scores, pos0, nrows, stride, nv_max);

        for (0..nrows) |b| {
            const nv_b = try visibleBlocks(pos0, @intCast(b));
            const q_row = iq[b * SCORE_Q_ROW_ELEMS ..][0..SCORE_Q_ROW_ELEMS];
            const s_row = scores[b * stride ..][0..stride];
            for (0..nv_max) |c| {
                if (c >= nv_b) {
                    try std.testing.expectEqual(neg_inf_bits, @as(u32, @bitCast(s_row[c])));
                    continue;
                }
                const got = s_row[c];
                try std.testing.expect(std.math.isFinite(got));
                // Never -0.0.
                if (got == 0.0) try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(got)));
                const ora = scoreOracleF64(q_row, ip[c * SCORE_HEAD_DIM ..][0..SCORE_HEAD_DIM]);
                try std.testing.expect(@abs(@as(f64, got) - ora.val) <= ora.bound);
            }
            for (nv_max..stride) |c| {
                try std.testing.expectEqual(canary_bits, @as(u32, @bitCast(s_row[c])));
            }
        }
    }

    // 3. Exact bit-level pins: hardware scale literal (0x3db5_04f3), single-rounding FMA vs unfused
    //    mul+add (`v_fma_mix_f32`), and `hwMaxZeroF32` exact handling of -0.0 / NaN / +min_subnormal.
    {
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(hwMaxZeroF32(@bitCast(@as(u32, 0x8000_0000))))));
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(hwMaxZeroF32(@bitCast(@as(u32, 0x7fc0_0000))))));
        try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(hwMaxZeroF32(-1.0))));
        try std.testing.expectEqual(@as(u32, 0x0000_0001), @as(u32, @bitCast(hwMaxZeroF32(@bitCast(@as(u32, 0x0000_0001))))));

        var iq_pin: [SCORE_Q_ROW_ELEMS]f32 = @splat(0.0);
        var ip_pin: [3 * SCORE_HEAD_DIM]f16 = @splat(@as(f16, 0.0));
        var sc_pin: [3]f32 = @splat(canary_f32);

        // Block 0: exact dot = 1.0 on head 0 -> score MUST equal exact literal 0x3db5_04f3.
        iq_pin[0] = 1.0;
        ip_pin[0] = @as(f16, 1.0);
        // Block 1: catastrophic cancellation where fused `fma((1+2^-10), (1+2^-23), -1.0)` preserves
        // the `2^-33` low term (`2^-10 + 2^-23 + 2^-33` = `0x3a80_0401`), whereas unfused mul+add
        // drops it (`2^-10 + 2^-23` = `0x3a80_0400`).
        iq_pin[1] = -1.0;
        iq_pin[2] = @bitCast(@as(u32, 0x3f80_0001)); // 1 + 2^-23
        ip_pin[SCORE_HEAD_DIM + 1] = @as(f16, 1.0);
        ip_pin[SCORE_HEAD_DIM + 2] = @bitCast(@as(u16, 0x3c01)); // 1 + 2^-10
        // Block 2: 4 nonzero heads via dim 3 (all four heads active with k=1.0_f16) pinning the
        // exact 4-term `v_fma_f32` head reduction chain (`h = 0, 1, 2, 3`) bit-for-bit:
        //   relus = [0x4100_0001, 0x3f80_0001, 0x3500_0000, 0x3500_0000]
        //   forward fused `v_fma_f32` (h=0..3)   == 0x3f4b_a595
        //   unfused `r * scale + total` (h=0..3) == 0x3f4b_a594 (killed)
        //   reversed fused `v_fma_f32` (h=3..0)  == 0x3f4b_a594 (killed)
        iq_pin[0 * SCORE_HEAD_DIM + 3] = @bitCast(@as(u32, 0x4100_0001));
        iq_pin[1 * SCORE_HEAD_DIM + 3] = @bitCast(@as(u32, 0x3f80_0001));
        iq_pin[2 * SCORE_HEAD_DIM + 3] = @bitCast(@as(u32, 0x3500_0000));
        iq_pin[3 * SCORE_HEAD_DIM + 3] = @bitCast(@as(u32, 0x3500_0000));
        ip_pin[2 * SCORE_HEAD_DIM + 3] = @as(f16, 1.0);

        try qsaScoreRef(&iq_pin, &ip_pin, &sc_pin, 11, 1, 3, 3);
        // Independent literal pin matching `qsa_score.s` (`v_fma_f32 ..., 0x3db504f3, ...`) — NOT
        // referencing `SCORE_IDX_SCALE_BITS` so mutating the constant is caught.
        try std.testing.expectEqual(@as(u32, 0x3db5_04f3), @as(u32, @bitCast(sc_pin[0])));
        // Independent literal pin for fused `fma(0x3a80_0401, 0x3db5_04f3, 0.0) == 0x38b5_0a9d`
        // (unfused mul+add produces `fma(0x3a80_0400, 0x3db5_04f3, 0.0) == 0x38b5_0a9c` != 0x38b5_0a9d).
        try std.testing.expectEqual(@as(u32, 0x38b5_0a9d), @as(u32, @bitCast(sc_pin[1])));
        // Independent literal pin for the 4-head `v_fma_f32` reduction chain (`h = 0..3`).
        try std.testing.expectEqual(@as(u32, 0x3f4b_a595), @as(u32, @bitCast(sc_pin[2])));
    }
}

test "quickgroup-rdna-attn: validateScoreDispatch rejects invalid shapes, overflow, and short buffers" {
    try std.testing.expectError(ScoreDispatchError.ZeroRows, validateScoreDispatch(0, 0, 16, 16, 512, 2048, 16));
    try std.testing.expectError(ScoreDispatchError.ZeroBlocks, validateScoreDispatch(0, 1, 16, 0, 512, 2048, 16));
    try std.testing.expectError(ScoreDispatchError.BlocksOverflow, validateScoreDispatch(0, 1, SCORE_MAX_BLOCKS + 1, SCORE_MAX_BLOCKS + 1, 512, std.math.maxInt(usize), std.math.maxInt(usize)));
    try std.testing.expectError(ScoreDispatchError.PositionOverflow, validateScoreDispatch(std.math.maxInt(u32), 1, 16, 16, 512, 2048, 16));
    try std.testing.expectError(ScoreDispatchError.StrideTooSmall, validateScoreDispatch(16, 1, 15, 16, 512, 2048, 16));
    try std.testing.expectError(ScoreDispatchError.RowOffsetOverflow, validateScoreDispatch(16, 1, 0x4000_0000, 16, 512, 2048, std.math.maxInt(usize)));
    try std.testing.expectError(ScoreDispatchError.QueryTooSmall, validateScoreDispatch(16, 2, 16, 16, 1023, 2048, 32));
    try std.testing.expectError(ScoreDispatchError.KeysTooSmall, validateScoreDispatch(16, 2, 16, 16, 1024, 2047, 32));
    try std.testing.expectError(ScoreDispatchError.ScoresTooSmall, validateScoreDispatch(16, 2, 16, 16, 1024, 2048, 31));
    try std.testing.expectEqual(@as(u32, 1), scoreWorkgroupsX(1));
    try std.testing.expectEqual(@as(u32, 1), scoreWorkgroupsX(128));
    try std.testing.expectEqual(@as(u32, 2), scoreWorkgroupsX(129));
    try validateScoreDispatch(16, 2, 16, 16, 1024, 2048, 32);
}

test "quickgroup-rdna-attn: qsaAttn+qsaCombine == qsaAttnPf == independent f64 oracle across dense and sparse+tail" {
    const a = std.testing.allocator;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(ATTN_HEAD_DIM)));

    var prng = std.Random.DefaultPrng.init(0x5153_4154_544e_3132);
    const rng = prng.random();

    // Test 3 regimes:
    //  1) Dense single-chunk (pos0=10, nrows=2 -> r=10,11; n_cells=11,12; 1 chunk)
    //  2) Dense multi-chunk (pos0=130, nrows=2 -> r=130,131; n_cells=131,132; 3 chunks)
    //  3) Sparse + tail (pos0=2100, nrows=2 -> r=2100,2101; nv=525 > 512; tail=1,2; 33 chunks!)
    const cases = [_]struct { pos0: u32, nrows: u32 }{
        .{ .pos0 = 10, .nrows = 2 },
        .{ .pos0 = 130, .nrows = 2 },
        .{ .pos0 = 2100, .nrows = 2 },
    };

    for (cases) |tc| {
        const kv_slots: usize = @intCast(tc.pos0 + tc.nrows);
        const nrows: usize = @intCast(tc.nrows);

        const q = try a.alloc(f32, nrows * ATTN_Q_ROW_ELEMS);
        defer a.free(q);
        const k_cache = try a.alloc(f32, kv_slots * ATTN_KV_ROW_ELEMS);
        defer a.free(k_cache);
        const v_cache = try a.alloc(f32, kv_slots * ATTN_KV_ROW_ELEMS);
        defer a.free(v_cache);
        const gate = try a.alloc(f32, nrows * ATTN_Q_ROW_ELEMS);
        defer a.free(gate);
        const sel = try a.alloc(u32, nrows * ROW_SEL_STRIDE_U32);
        defer a.free(sel);
        const part_o = try a.alloc(f32, nrows * ATTN_Q_HEADS * ATTN_MAX_CHUNKS * ATTN_HEAD_DIM);
        defer a.free(part_o);
        const part_ml = try a.alloc(f32, nrows * ATTN_Q_HEADS * ATTN_MAX_CHUNKS * 2);
        defer a.free(part_ml);
        const out_split = try a.alloc(f32, nrows * ATTN_Q_ROW_ELEMS);
        defer a.free(out_split);
        const out_pf = try a.alloc(f32, nrows * ATTN_Q_ROW_ELEMS);
        defer a.free(out_pf);

        for (q) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        for (k_cache) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        for (v_cache) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
        for (gate) |*v| v.* = (rng.float(f32) - 0.5) * 3.0;
        @memset(sel, 0);
        // Populate valid ascending sparse block IDs (skipping blocks 0..12 to test non-trivial gather).
        for (0..nrows) |row| {
            const r = tc.pos0 + @as(u32, @intCast(row));
            const nv = (r + 1) >> 2;
            const srow = sel[row * ROW_SEL_STRIDE_U32 ..][0..ROW_SEL_STRIDE_U32];
            srow[0] = @min(nv, TOPK);
            srow[1] = nv;
            srow[2] = if (nv <= TOPK) 0 else 1;
            if (nv > TOPK) {
                for (0..TOPK) |bi| srow[ROW_HEADER_U32 + bi] = @intCast(bi + (nv - TOPK));
            }
        }

        try qsaAttnRef(q, k_cache, v_cache, sel, part_o, part_ml, tc.pos0, tc.nrows, scale, UnaryOracle.IEEE_FALLBACK);
        try qsaCombineRef(out_split, gate, part_o, part_ml, tc.pos0, tc.nrows, UnaryOracle.IEEE_FALLBACK);
        try qsaAttnPfRef(out_pf, q, k_cache, v_cache, gate, sel, tc.pos0, tc.nrows, scale, UnaryOracle.IEEE_FALLBACK);

        // Verify split-K == single-pass prefill == independent f64 softmax+sigmoid oracle.
        var max_split_pf: f64 = 0.0;
        var max_split_f64: f64 = 0.0;
        var max_pf_f64: f64 = 0.0;

        for (0..nrows) |row| {
            const r = tc.pos0 + @as(u32, @intCast(row));
            const n_cells: usize = @intCast(attnRowCells(r));
            const srow = sel[row * ROW_SEL_STRIDE_U32 ..][0..ROW_SEL_STRIDE_U32];
            const logits_f64 = try a.alloc(f64, n_cells);
            defer a.free(logits_f64);

            for (0..ATTN_Q_HEADS) |h| {
                const g = h >> 3;
                const rh = row * ATTN_Q_HEADS + h;
                const q_h = q[rh * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
                const g_h = gate[rh * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
                var m64: f64 = -std.math.inf(f64);
                for (0..n_cells) |ci| {
                    const cell = qsaAttnCellId(r, srow, ci);
                    const k_r = k_cache[cell * ATTN_KV_ROW_ELEMS + g * ATTN_HEAD_DIM ..][0..ATTN_HEAD_DIM];
                    var dot: f64 = 0.0;
                    for (0..ATTN_HEAD_DIM) |d| dot += @as(f64, q_h[d]) * @as(f64, k_r[d]);
                    const sc = dot * @as(f64, scale);
                    logits_f64[ci] = sc;
                    if (sc > m64) m64 = sc;
                }
                var sum_e: f64 = 0.0;
                for (0..n_cells) |ci| {
                    logits_f64[ci] = @exp(logits_f64[ci] - m64);
                    sum_e += logits_f64[ci];
                }
                for (0..ATTN_HEAD_DIM) |d| {
                    var o64: f64 = 0.0;
                    for (0..n_cells) |ci| {
                        const cell = qsaAttnCellId(r, srow, ci);
                        o64 += logits_f64[ci] * @as(f64, v_cache[cell * ATTN_KV_ROW_ELEMS + g * ATTN_HEAD_DIM + d]);
                    }
                    const sig64 = 1.0 / (1.0 + @exp(-@as(f64, g_h[d])));
                    const want = (o64 / sum_e) * sig64;
                    const gs: f64 = @floatCast(out_split[rh * ATTN_HEAD_DIM + d]);
                    const gp: f64 = @floatCast(out_pf[rh * ATTN_HEAD_DIM + d]);
                    max_split_pf = @max(max_split_pf, @abs(gs - gp));
                    max_split_f64 = @max(max_split_f64, @abs(gs - want));
                    max_pf_f64 = @max(max_pf_f64, @abs(gp - want));
                }
            }
        }
        try std.testing.expect(max_split_pf < 1e-5);
        try std.testing.expect(max_split_f64 < 1e-5);
        try std.testing.expect(max_pf_f64 < 1e-5);
    }

    // Fail-closed validation checks.
    try std.testing.expectError(AttnDispatchError.ZeroRows, validateAttnDispatch(0, 0, 1, 1, 1, 1, 1, 1));
    try std.testing.expectError(AttnDispatchError.RowsOverflow, validateAttnDispatch(0, ATTN_MAX_ROWS_SPLIT + 1, std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize), std.math.maxInt(usize)));
    try std.testing.expectError(AttnDispatchError.OutTooSmall, validateCombineDispatch(0, 1, 0, ATTN_Q_ROW_ELEMS, ATTN_Q_HEADS * ATTN_MAX_CHUNKS * ATTN_HEAD_DIM, ATTN_Q_HEADS * ATTN_MAX_CHUNKS * 2));
    try std.testing.expectError(AttnDispatchError.GateTooSmall, validateAttnPfDispatch(0, 1, ATTN_Q_ROW_ELEMS, ATTN_Q_ROW_ELEMS, ATTN_KV_ROW_ELEMS, ATTN_KV_ROW_ELEMS, 0, ROW_SEL_STRIDE_U32));
}

test "quickgroup-rdna-attn: every gfx1201 kernel loads workgroup_id_x from ttmp9 and uses symbolic s_wait_alu" {
    const sources = [_][]const u8{
        QSA_TOPK_GFX1201_ASM,
        QSA_SCORE_GFX1201_ASM,
        QSA_ATTN_GFX1201_ASM,
        QSA_COMBINE_GFX1201_ASM,
        QSA_ATTN_PF_GFX1201_ASM,
        QSA_QK_ROPE_KV16_GFX1201_ASM,
        QSA_ATTN_KV16_GFX1201_ASM,
        QSA_ATTN_PF_KV16_GFX1201_ASM,
    };
    for (sources) |src| {
        if (std.mem.indexOf(u8, src, ".amdhsa_system_sgpr_workgroup_id_x 1") != null) {
            try std.testing.expect(std.mem.indexOf(u8, src, "ttmp9") != null);
        }
        try std.testing.expect(std.mem.indexOf(u8, src, "s_wait_alu 0x") == null);
        try std.testing.expect(std.mem.indexOf(u8, src, "s_wait_alu      0x") == null);
    }
}

test "quickgroup-rdna-attn: Wave 1B KV16 launch validators enforce 64-row k_qsa_attn_kv16 cap and scratch/buffer bounds" {
    const big = std.math.maxInt(usize);
    // k_qsa_attn_kv16: nrows == 64 accepted, nrows == 65 refused!
    try validateQsaAttnKv16Dispatch(16384, 64, big, big, big, big, big, big);
    try std.testing.expectError(Kv16DispatchError.RowsOverflow, validateQsaAttnKv16Dispatch(0, 65, big, big, big, big, big, big));
    try std.testing.expectError(Kv16DispatchError.ZeroRows, validateQsaAttnKv16Dispatch(0, 0, big, big, big, big, big, big));
    try std.testing.expectError(Kv16DispatchError.KCacheTooSmall, validateQsaAttnKv16Dispatch(100, 4, big, 103 * ATTN_KV_ROW_ELEMS, big, big, big, big));

    // pf_qsa_fattn_kv16 mode 0: nrows == 2048 accepted, nrows == 2049 and short KS/VS refused!
    try validatePfQsaFattnKv16Dispatch(1024, 2048, big, big, big, big, big, big);
    try std.testing.expectError(Kv16DispatchError.RowsOverflow, validatePfQsaFattnKv16Dispatch(0, 2049, big, big, big, big, big, big));
    try std.testing.expectError(Kv16DispatchError.SplitScratchTooSmall, validatePfQsaFattnKv16Dispatch(0, 4, big, 4 * 2 * 512 - 1, big, big, big, big));

    // pf_qsa_fattn_kv16 mode 1: whole 4-token blocks [first_block .. first_block + n_blocks);
    // K/V caches must be readable up to ceil4(total_tokens) (up to 3 rows past last token).
    const kv_13b = 13 * 4 * ATTN_KV_ROW_ELEMS;
    const sp_13b = 13 * 4 * 2 * 512;
    try validatePfQsaFattnKv16SplitDispatch(10, 3, kv_13b, kv_13b, sp_13b, sp_13b);
    try std.testing.expectError(Kv16DispatchError.ZeroRows, validatePfQsaFattnKv16SplitDispatch(10, 0, big, big, big, big));
    try std.testing.expectError(Kv16DispatchError.PosOverflow, validatePfQsaFattnKv16SplitDispatch(std.math.maxInt(u32) - 1, 2, big, big, big, big));
    try std.testing.expectError(Kv16DispatchError.PosOverflow, validatePfQsaFattnKv16SplitDispatch(1 << 30, 1, big, big, big, big));
    // 49 tokens -> 13 blocks -> 52 KV rows required; 51 rows (or 49 rows) must fail closed!
    try std.testing.expectError(Kv16DispatchError.KCacheTooSmall, validatePfQsaFattnKv16SplitDispatch(10, 3, 51 * ATTN_KV_ROW_ELEMS, kv_13b, sp_13b, sp_13b));
    try std.testing.expectError(Kv16DispatchError.VCacheTooSmall, validatePfQsaFattnKv16SplitDispatch(10, 3, kv_13b, 49 * ATTN_KV_ROW_ELEMS, sp_13b, sp_13b));
    try std.testing.expectError(Kv16DispatchError.SplitScratchTooSmall, validatePfQsaFattnKv16SplitDispatch(10, 3, kv_13b, kv_13b, sp_13b - 1, sp_13b));
    try std.testing.expectError(Kv16DispatchError.SplitScratchTooSmall, validatePfQsaFattnKv16SplitDispatch(10, 3, kv_13b, kv_13b, sp_13b, sp_13b - 1));

    // k_qsa_qk_rope_kv16: nrows > 1820 accepted up to QK_ROPE_KV16_MAX_ROWS, +1 refused!
    try validateQsaQkRopeKv16Dispatch(16384, 2048, big, big, big, big, big, big, big, ATTN_HEAD_DIM, ATTN_HEAD_DIM);
    try std.testing.expectError(Kv16DispatchError.RowsOverflow, validateQsaQkRopeKv16Dispatch(0, QK_ROPE_KV16_MAX_ROWS + 1, big, big, big, big, big, big, big, ATTN_HEAD_DIM, ATTN_HEAD_DIM));
    try std.testing.expectError(Kv16DispatchError.NormTooSmall, validateQsaQkRopeKv16Dispatch(0, 1, big, big, big, big, big, big, big, ATTN_HEAD_DIM - 1, ATTN_HEAD_DIM));

    // k_qsa_attn_pf_kv16 (gfx1201): nrows == ATTN_PF_KV16_MAX_ROWS (2048) accepted, +1 refused!
    try validateQsaAttnPfKv16Dispatch(0, ATTN_PF_KV16_MAX_ROWS, big, big, big, big, big, big);
    try std.testing.expectError(Kv16DispatchError.RowsOverflow, validateQsaAttnPfKv16Dispatch(0, ATTN_PF_KV16_MAX_ROWS + 1, big, big, big, big, big, big));

    // B3: k_qsa_score single-owner grid rule (flat for nrows<=8 or gfx1201; 64x batched for gfx1151 nrows=9..512).
    try std.testing.expectEqual(@as(u32, 5), try qsaScoreGridX(true, 1, 600));
    try std.testing.expectEqual(@as(u32, 5), try qsaScoreGridX(true, 8, 600));
    try std.testing.expectEqual(@as(u32, 5 * 64), try qsaScoreGridX(true, 9, 600));
    try std.testing.expectEqual(@as(u32, 5 * 64), try qsaScoreGridX(true, 512, 600));
    try std.testing.expectError(Kv16DispatchError.RowsOverflow, qsaScoreGridX(true, 513, 600));
    try std.testing.expectError(Kv16DispatchError.ZeroRows, qsaScoreGridX(true, 0, 600));
    try std.testing.expectError(Kv16DispatchError.ZeroRows, qsaScoreGridX(true, 1, 0));
    // gfx1201 (QSA_SCORE_FLAT) always uses flat grid even for nrows > 8.
    try std.testing.expectEqual(@as(u32, 5), try qsaScoreGridX(false, 9, 600));
    try std.testing.expectEqual(@as(u32, 5), try qsaScoreGridX(false, 512, 600));

    // D2: k_qsa_iprep single-owner grid rule (1 WG for nrows<=8 at any pos0; ceil(nrows/8) for nrows>8 requiring pos0 % 4 == 0).
    try std.testing.expectEqual(@as(u32, 1), try qsaIprepGridX(1, 21));
    try std.testing.expectEqual(@as(u32, 1), try qsaIprepGridX(8, 23));
    try std.testing.expectEqual(@as(u32, 2), try qsaIprepGridX(9, 20));
    try std.testing.expectEqual(@as(u32, 3), try qsaIprepGridX(20, 0));
    try std.testing.expectError(Kv16DispatchError.ZeroRows, qsaIprepGridX(0, 0));
    try std.testing.expectError(Kv16DispatchError.PosOverflow, qsaIprepGridX(9, 21));
}
