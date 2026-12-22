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

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const ASM_CONTRACTS_MANIFEST: []const u8 = @embedFile("asm_contracts.tsv");
pub const PROVENANCE_MANIFEST: []const u8 = @embedFile("PROVENANCE.tsv");
pub const NOTICE_TEXT: []const u8 = @embedFile("NOTICE");

pub const QSA_TOPK_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_topk.s");
pub const QSA_TOPK_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_topk.s");
pub const QSA_SCORE_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_score.s");
pub const QSA_SCORE_GFX1201_ASM: []const u8 = @embedFile("kernels/gfx1201/qsa_score.s");

pub const PIN_PLASM_PR104: []const u8 = "03a86340fd07f29eeaeb0d4f21139b60143998b2";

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
                            (d_col >= ncols) or (d_ixj < ncols and x_col < x_ixj)
                        else
                            (d_ixj >= ncols) or (d_col < ncols and x_col > x_ixj);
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

    // Verify backends.tsv declarations for both chips and both kernels.
    for ([_][]const u8{
        "kernels/gfx1151/qsa_topk.s",
        "kernels/gfx1201/qsa_topk.s",
        "kernels/gfx1151/qsa_score.s",
        "kernels/gfx1201/qsa_score.s",
    }) |rel| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, rel),
        );
    }

    const blobs = [_]hsaco.ProvenanceBlob{
        .{ .local_path = "kernels/gfx1151/qsa_topk.s", .bytes = QSA_TOPK_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_topk.s", .bytes = QSA_TOPK_GFX1201_ASM },
        .{ .local_path = "kernels/gfx1151/qsa_score.s", .bytes = QSA_SCORE_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/qsa_score.s", .bytes = QSA_SCORE_GFX1201_ASM },
    };
    const pins = [_]hsaco.ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_PR104 },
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
