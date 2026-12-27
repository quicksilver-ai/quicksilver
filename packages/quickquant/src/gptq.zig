//! Block-wise Optimal Brain Quantization (GPTQ) for ALL `quick-quant` weight formats.
//!
//! Implements exact Cholesky-inverse GPTQ (Frantar et al., 2022) with:
//! - Optional `act_order` column reordering by descending `diag(H)` (with exact un-permutation
//!   back to original column order before final packing into `cfg.format`).
//! - Upper-triangular Cholesky factor `U` of `H^{-1}` (`U^T * U = H^{-1}`) so each block column
//!   update `W[:, j+1..col_end] -= err * U[j, j+1..col_end]` and lazy block update
//!   `W[:, col_end..] -= Err_blk * U[col_start..col_end, col_end..]` matches exact Schur-complement
//!   Hessian downdating.
//! - Format-aware scalar grids for all 27 `QuantFormat` targets (including FWHT-256 rotation of
//!   both `W` and `H` for HINT Hadamard formats).
//! - Unweighted `ErrorMetrics` plus exact Hessian-weighted output MSE
//!   `Tr((W - W_q) * H * (W - W_q)^T)`.

const std = @import("std");
const qf = @import("quickformats");
const hadamard = qf.hadamard;
const grid = qf.grid;
const calibrate = @import("calibrate.zig");
const eval_metrics = @import("metrics.zig");

const Allocator = std.mem.Allocator;

pub const GptqConfig = struct {
    block_size: usize = 128,
    damp_percent: f64 = 0.01,
    act_order: bool = true,
    format: qf.QuantFormat = .mlx_q4_g64,
};

pub const GptqResult = struct {
    packed_bytes: []u8,
    dequant_f32: []f32,
    metrics: eval_metrics.ErrorMetrics,
    /// Exact Hessian-weighted output distortion `Tr((W - W_q) * H * (W - W_q)^T)`.
    weighted_mse: f64,

    pub fn deinit(self: *GptqResult, allocator: Allocator) void {
        allocator.free(self.packed_bytes);
        allocator.free(self.dequant_f32);
    }
};

/// Orthonormal 256-point FWHT in `f64` for rotating the `[K, K]` Hessian (`R * H * R`) on HINT formats.
fn fwht256F64(block: *[256]f64) void {
    var step: usize = 1;
    while (step < 256) : (step <<= 1) {
        var idx: usize = 0;
        while (idx < 256) : (idx += step << 1) {
            for (0..step) |off| {
                const u = block[idx + off];
                const v = block[idx + off + step];
                block[idx + off] = u + v;
                block[idx + off + step] = u - v;
            }
        }
    }
    const inv_sqrt_256: f64 = 0.0625;
    for (block) |*elem| elem.* *= inv_sqrt_256;
}

/// Rotates symmetric `H` in place by signed block-diagonal `Q = S * H_256`: `H <- Q^T * H * Q = H_256 * (S * H * S) * H_256`.
fn rotateHessianH256(h_mat: []f64, cols: usize) void {
    const n_blocks = cols / 256;
    // Apply SplitMix64 sign flip on both sides: `H <- S * H * S`.
    for (0..cols) |r| {
        const sr: f64 = @floatCast(qf.splitmixSign(@intCast(r)));
        for (0..cols) |c| {
            const sc: f64 = @floatCast(qf.splitmixSign(@intCast(c)));
            h_mat[r * cols + c] *= sr * sc;
        }
    }
    // Rotate rows: `H <- (S * H * S) * H_256`.
    for (0..cols) |r| {
        for (0..n_blocks) |b| {
            const seg = h_mat[r * cols + b * 256 .. r * cols + (b + 1) * 256];
            fwht256F64(seg[0..256]);
        }
    }
    // Rotate columns: `H <- H_256 * (S * H * S) * H_256`.
    var col_buf: [256]f64 = undefined;
    for (0..cols) |c| {
        for (0..n_blocks) |b| {
            const base_r = b * 256;
            for (0..256) |i| col_buf[i] = h_mat[(base_r + i) * cols + c];
            fwht256F64(&col_buf);
            for (0..256) |i| h_mat[(base_r + i) * cols + c] = col_buf[i];
        }
    }
    // Re-enforce exact symmetry.
    for (0..cols) |i| {
        for (i + 1 .. cols) |j| {
            const sym = 0.5 * (h_mat[i * cols + j] + h_mat[j * cols + i]);
            h_mat[i * cols + j] = sym;
            h_mat[j * cols + i] = sym;
        }
    }
}

fn descDiagLessThan(diag: []const f64, a: usize, b: usize) bool {
    const da = diag[a];
    const db = diag[b];
    if (da != db) return da > db;
    return a < b;
}

/// Computes exact Hessian-weighted output MSE `Tr((W - W_q) * H * (W - W_q)^T)`.
///
/// Since `H = (2 / N) * X^T X`, this equals `(2 / N) * || (W - W_q) X^T ||_F^2`.
pub fn computeWeightedMse(
    orig_weights: []const f32,
    quant_weights: []const f32,
    rows: usize,
    cols: usize,
    hessian_kk: []const f64,
) f64 {
    if (rows == 0 or cols == 0) return 0.0;
    const total_w = std.math.mul(usize, rows, cols) catch return 0.0;
    const total_h = std.math.mul(usize, cols, cols) catch return 0.0;
    if (orig_weights.len < total_w or quant_weights.len < total_w or hessian_kk.len < total_h) return 0.0;

    var total: f64 = 0.0;
    for (0..rows) |r| {
        const w_row = orig_weights[r * cols .. (r + 1) * cols];
        const q_row = quant_weights[r * cols .. (r + 1) * cols];
        for (0..cols) |i| {
            const wi = w_row[i];
            const qi = q_row[i];
            const di: f64 = (if (std.math.isFinite(wi)) @as(f64, wi) else 0.0) -
                (if (std.math.isFinite(qi)) @as(f64, qi) else 0.0);
            if (di == 0.0) continue;
            const h_row = hessian_kk[i * cols .. (i + 1) * cols];
            var hd: f64 = 0.0;
            for (0..cols) |j| {
                const wj = w_row[j];
                const qj = q_row[j];
                const dj: f64 = (if (std.math.isFinite(wj)) @as(f64, wj) else 0.0) -
                    (if (std.math.isFinite(qj)) @as(f64, qj) else 0.0);
                const hij = h_row[j];
                if (std.math.isFinite(hij)) {
                    hd += hij * dj;
                }
            }
            total += di * hd;
        }
    }
    return if (total > 0.0 and std.math.isFinite(total)) total else 0.0;
}

/// Runs block-wise Cholesky-inverse GPTQ on a `[rows, cols]` weight matrix using `[cols, cols]`
/// Hessian `hessian_kk`, packing the error-compensated result into `cfg.format`.
pub fn quantizeMatrixGptq(
    allocator: Allocator,
    weights: []const f32,
    rows: usize,
    cols: usize,
    hessian_kk: []const f64,
    cfg: GptqConfig,
) !GptqResult {
    if (rows == 0 or cols == 0) return error.InvalidShape;
    const total_elems = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    const h_elems = std.math.mul(usize, cols, cols) catch return error.InvalidShape;
    if (weights.len < total_elems or hessian_kk.len < h_elems) return error.InvalidShape;

    const fmt_bs = cfg.format.blockSize();
    if (cols % fmt_bs != 0) return error.InvalidShape;
    const sub_g = grid.subGroupSize(cfg.format);
    const subgroups_per_blk = fmt_bs / sub_g;
    const num_subgroups = cols / sub_g;
    const num_blocks = cols / fmt_bs;
    const is_hint = grid.isHintFormat(cfg.format);

    // Prepare sanitized working weights and symmetric Hessian (rotating both for HINT formats).
    const w_base = try allocator.alloc(f32, total_elems);
    defer allocator.free(w_base);
    for (0..total_elems) |i| {
        const v = weights[i];
        w_base[i] = if (std.math.isFinite(v)) v else 0.0;
    }

    const h_base = try allocator.alloc(f64, h_elems);
    defer allocator.free(h_base);
    for (0..cols) |i| {
        const d = hessian_kk[i * cols + i];
        h_base[i * cols + i] = if (std.math.isFinite(d)) d else 0.0;
        for (i + 1 .. cols) |j| {
            const a_ij = hessian_kk[i * cols + j];
            const a_ji = hessian_kk[j * cols + i];
            const c_ij: f64 = if (std.math.isFinite(a_ij)) a_ij else 0.0;
            const c_ji: f64 = if (std.math.isFinite(a_ji)) a_ji else 0.0;
            const sym = 0.5 * (c_ij + c_ji);
            h_base[i * cols + j] = sym;
            h_base[j * cols + i] = sym;
        }
    }

    if (is_hint) {
        for (0..rows) |r| {
            for (0..num_blocks) |b| {
                const seg = w_base[r * cols + b * 256 .. r * cols + (b + 1) * 256];
                const k_base: u64 = @as(u64, @intCast(b)) * 256;
                for (0..256) |i| seg[i] *= qf.splitmixSign(k_base + @as(u64, @intCast(i)));
                hadamard.fwht256(seg[0..256]);
            }
        }
        rotateHessianH256(h_base, cols);
    }

    // Record original diagonals for `act_order` sorting BEFORE replacing dead channels.
    const orig_diag = try allocator.alloc(f64, cols);
    defer allocator.free(orig_diag);
    for (0..cols) |c| {
        const d = h_base[c * cols + c];
        orig_diag[c] = if (std.math.isFinite(d)) d else -std.math.inf(f64);
    }

    // Decouple dead channels (`diag <= 0`) so Cholesky inversion is well-conditioned.
    for (0..cols) |i| {
        if (!(h_base[i * cols + i] > 0.0)) {
            for (0..cols) |j| {
                h_base[i * cols + j] = 0.0;
                h_base[j * cols + i] = 0.0;
            }
            h_base[i * cols + i] = 1.0;
        }
    }

    // Build column permutation (`act_order` sorts descending by original `diag(H)`).
    const perm = try allocator.alloc(usize, cols);
    defer allocator.free(perm);
    for (0..cols) |c| perm[c] = c;
    if (cfg.act_order) {
        std.sort.block(usize, perm, @as([]const f64, orig_diag), descDiagLessThan);
    }

    // Permute Hessian and compute `U = choleskyUpper(choleskyInverse(H_perm))`.
    const h_perm = try allocator.alloc(f64, h_elems);
    defer allocator.free(h_perm);
    for (0..cols) |i| {
        const pi = perm[i];
        for (0..cols) |j| {
            h_perm[i * cols + j] = h_base[pi * cols + perm[j]];
        }
    }

    const h_inv = try calibrate.choleskyInverse(allocator, h_perm, cols, cfg.damp_percent);
    defer allocator.free(h_inv);
    const h_inv_upper = try calibrate.choleskyUpper(allocator, h_inv, cols);
    defer allocator.free(h_inv_upper);

    // Precompute per-(row, subgroup) quantization parameters in original column order.
    const total_subgroups = std.math.mul(usize, rows, num_subgroups) catch return error.InvalidShape;
    const group_params = try allocator.alloc(grid.GroupParam, total_subgroups);
    defer allocator.free(group_params);
    for (0..rows) |r| {
        const w_row = w_base[r * cols .. (r + 1) * cols];
        const p_row = group_params[r * num_subgroups .. (r + 1) * num_subgroups];
        for (0..num_blocks) |b| {
            grid.computeBlockParams(
                cfg.format,
                w_row[b * fmt_bs .. (b + 1) * fmt_bs],
                p_row[b * subgroups_per_blk .. (b + 1) * subgroups_per_blk],
            );
        }
    }

    // Permuted `f64` working matrix and `f32` quantized output matrix.
    const w_work = try allocator.alloc(f64, total_elems);
    defer allocator.free(w_work);
    for (0..rows) |r| {
        const src_row = w_base[r * cols .. (r + 1) * cols];
        const dst_row = w_work[r * cols .. (r + 1) * cols];
        for (0..cols) |j| {
            dst_row[j] = src_row[perm[j]];
        }
    }

    const q_work = try allocator.alloc(f32, total_elems);
    defer allocator.free(q_work);

    const blk_sz = @min(@max(cfg.block_size, 1), cols);
    const err_elems = std.math.mul(usize, rows, blk_sz) catch return error.InvalidShape;
    const err_blk = try allocator.alloc(f64, err_elems);
    defer allocator.free(err_blk);

    // Temporary buffer for refreshing dynamic block params when `!cfg.act_order`.
    const blk_tmp = try allocator.alloc(f32, fmt_bs);
    defer allocator.free(blk_tmp);

    // Exact block-wise GPTQ column quantization & Schur-complement error propagation.
    var col_start: usize = 0;
    while (col_start < cols) {
        const col_end = @min(col_start + blk_sz, cols);
        const count = col_end - col_start;

        for (col_start..col_end) |j| {
            if (!cfg.act_order and (j % fmt_bs) == 0) {
                const blk_idx = j / fmt_bs;
                for (0..rows) |r| {
                    const w_row = w_work[r * cols .. (r + 1) * cols];
                    for (0..fmt_bs) |t| blk_tmp[t] = @floatCast(w_row[j + t]);
                    const p_row = group_params[r * num_subgroups .. (r + 1) * num_subgroups];
                    grid.computeBlockParams(
                        cfg.format,
                        blk_tmp,
                        p_row[blk_idx * subgroups_per_blk .. (blk_idx + 1) * subgroups_per_blk],
                    );
                }
            }

            const local_j = j - col_start;
            const orig_col = perm[j];
            const sg_idx = orig_col / sub_g;
            const u_row = h_inv_upper[j * cols .. (j + 1) * cols];
            const diag = u_row[j];
            const inv_diag: f64 = if (diag > 1e-30 and std.math.isFinite(diag)) 1.0 / diag else 0.0;

            for (0..rows) |r| {
                const w_row = w_work[r * cols .. (r + 1) * cols];
                const w_val = w_row[j];
                const param = group_params[r * num_subgroups + sg_idx];
                const q_val = grid.quantizeScalar(@floatCast(w_val), param);
                q_work[r * cols + j] = q_val;

                const err = (w_val - @as(f64, q_val)) * inv_diag;
                err_blk[r * count + local_j] = err;

                // Update remaining columns inside the current block `j+1 .. col_end`.
                for (j + 1 .. col_end) |c| {
                    w_row[c] -= err * u_row[c];
                }
            }
        }

        // Lazy block update: `W[:, col_end..] -= Err_blk * U[col_start..col_end, col_end..]`.
        if (col_end < cols) {
            for (0..rows) |r| {
                const w_row = w_work[r * cols .. (r + 1) * cols];
                const e_row = err_blk[r * count .. (r + 1) * count];
                for (0..count) |lp| {
                    const err = e_row[lp];
                    if (err == 0.0) continue;
                    const u_row = h_inv_upper[(col_start + lp) * cols .. (col_start + lp + 1) * cols];
                    for (col_end..cols) |c| {
                        w_row[c] -= err * u_row[c];
                    }
                }
            }
        }

        col_start = col_end;
    }

    // Un-permute back to original column order before final format packing.
    const q_unperm = try allocator.alloc(f32, total_elems);
    defer allocator.free(q_unperm);
    for (0..rows) |r| {
        const src_row = q_work[r * cols .. (r + 1) * cols];
        const dst_row = q_unperm[r * cols .. (r + 1) * cols];
        for (0..cols) |j| {
            dst_row[perm[j]] = src_row[j];
        }
    }

    // Pack final error-compensated weights into `cfg.format` and dequantize for exact metrics.
    const row_bytes = try qf.serializedBytes(cfg.format, cols);
    const total_bytes = std.math.mul(usize, rows, row_bytes) catch return error.InvalidShape;
    const packed_bytes = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(packed_bytes);
    const dequant_f32 = try allocator.alloc(f32, total_elems);
    errdefer allocator.free(dequant_f32);

    for (0..rows) |r| {
        const q_row = q_unperm[r * cols .. (r + 1) * cols];
        const dst_row = packed_bytes[r * row_bytes .. (r + 1) * row_bytes];
        const deq_row = dequant_f32[r * cols .. (r + 1) * cols];
        if (cfg.format == .bitnet_i2_s) {
            // Preserve the GPTQ block scale `gamma` directly instead of re-estimating `mean(|q_row|)`.
            const n_blks = cols / 256;
            for (0..n_blks) |bi| {
                const gamma = group_params[r * num_subgroups + bi].scale;
                const inv_g: f32 = if (gamma > 0.0 and std.math.isFinite(gamma)) 1.0 / gamma else 0.0;
                const o = dst_row[bi * 68 .. (bi + 1) * 68];
                @memset(o[0..64], 0);
                for (0..256) |i| {
                    const v = q_row[bi * 256 + i];
                    const t: i32 = if (std.math.isFinite(v) and inv_g > 0.0)
                        @intFromFloat(std.math.clamp(@round(v * inv_g), -1.0, 1.0))
                    else
                        0;
                    const code: u8 = @intCast(t + 1);
                    o[i >> 2] |= (code & 0x3) << @intCast((i & 3) * 2);
                }
                std.mem.writeInt(u32, o[64..68], @bitCast(gamma), .little);
            }
        } else if (is_hint) {
            // `q_row` is still rotated and lies on the grid of `group_params`. A new estimate of
            // the scale and the table rows would quantize it a second time.
            const bb = cfg.format.blockBytes();
            const p_row = group_params[r * num_subgroups .. (r + 1) * num_subgroups];
            for (0..num_blocks) |b| {
                const params = p_row[b * subgroups_per_blk .. (b + 1) * subgroups_per_blk];
                try qf.packHintBlock(cfg.format, q_row[b * 256 ..][0..256], params, dst_row[b * bb .. (b + 1) * bb]);
            }
        } else {
            _ = try qf.quantizeRow(cfg.format, q_row, dst_row);
        }
        try qf.dequantizeRow(cfg.format, dst_row, deq_row);
    }

    const metrics = eval_metrics.computeErrorMetrics(weights[0..total_elems], dequant_f32);
    const weighted_mse = computeWeightedMse(weights[0..total_elems], dequant_f32, rows, cols, hessian_kk);

    return .{
        .packed_bytes = packed_bytes,
        .dequant_f32 = dequant_f32,
        .metrics = metrics,
        .weighted_mse = weighted_mse,
    };
}
