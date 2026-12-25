// SPDX-License-Identifier: Apache-2.0
//! Standalone direct-ROCr HSA parity harness for AMD RDNA kernel groups (#207, #310).
//!
//! Loads pre-built HSACO COv6 code objects directly through `libhsa-runtime64.so` (bound via
//! `plugin_boundary`, zero HIP / `libamdhip64`, zero ROCm SDK compile-time headers), verifies the
//! exact CI-printed HSACO SHA-256 BEFORE loading, dispatches every test case against the
//! single-owner Zig CPU reference, runs a mandatory planted wrong-kernel negative check (which
//! MUST fail comparison), and logs the command plus all five audit SHA-256 digests:
//!   - `hsaco_sha256`
//!   - `wrong_hsaco_sha256`
//!   - `inputs_sha256`
//!   - `expected_outputs_sha256`
//!   - `script_sha256`
//!
//! Exit codes:
//!   0 — bit-exact parity PASS + planted wrong kernel rejected
//!   1 — parity mismatch, SHA-256 mismatch, planted wrong kernel passed, or runtime failure
//!   2 — CLI usage error
//!   3 — `libhsa-runtime64.so` unavailable (fail-closed; never treated as pass)

const std = @import("std");
const fsopen = @import("fsopen");
const kg_common = @import("quickgroup_common");
const hsa = kg_common.hsa_loader;
const hsa_runtime = @import("rdna_hsa_runtime.zig");
const rdna_sampling = @import("quickgroup_rdna_sampling");
const rdna_attn = @import("quickgroup_rdna_attn");
const rdna_recurrent = @import("quickgroup_rdna_recurrent");
const tt = kg_common.transcendental_table;
const kg_formats = @import("quickgroup_formats");
const qf = @import("quickformats");

const MAX_HSACO_BYTES: usize = 64 * 1024 * 1024;
const MAX_QST1_BYTES: usize = 256 * 1024 * 1024;
const MAX_SCRIPT_BYTES: usize = 4 * 1024 * 1024;
const DISPATCH_TIMEOUT_NS: u64 = 10_000_000_000;
const DEFAULT_SEED: u64 = 0x5153_414D_4450_3201;

const CANARY_IDX: u32 = 0xDEAD_BEEF;
const CANARY_VAL_BITS: u32 = 0x7FC0_1234;

pub const KernelChoice = enum {
    k_qsa_samp_topk,
    k_qsa_topk,
    k_qsa_score,
    k_qsa_attn,
    k_qsa_combine,
    k_qsa_attn_pf,
    pf_gdn_scan,
    qs_fmt_quant_q8_1_f32,

    pub fn parse(s: []const u8) ?KernelChoice {
        if (std.mem.eql(u8, s, "k_qsa_samp_topk")) return .k_qsa_samp_topk;
        if (std.mem.eql(u8, s, "k_qsa_topk")) return .k_qsa_topk;
        if (std.mem.eql(u8, s, "k_qsa_score")) return .k_qsa_score;
        if (std.mem.eql(u8, s, "k_qsa_attn")) return .k_qsa_attn;
        if (std.mem.eql(u8, s, "k_qsa_combine")) return .k_qsa_combine;
        if (std.mem.eql(u8, s, "k_qsa_attn_pf")) return .k_qsa_attn_pf;
        if (std.mem.eql(u8, s, "pf_gdn_scan")) return .pf_gdn_scan;
        if (std.mem.eql(u8, s, "qs_fmt_quant_q8_1_f32")) return .qs_fmt_quant_q8_1_f32;
        return null;
    }

    pub fn entryName(self: KernelChoice) []const u8 {
        return switch (self) {
            .k_qsa_samp_topk => "k_qsa_samp_topk",
            .k_qsa_topk => "k_qsa_topk",
            .k_qsa_score => "k_qsa_score",
            .k_qsa_attn => "k_qsa_attn",
            .k_qsa_combine => "k_qsa_combine",
            .k_qsa_attn_pf => "k_qsa_attn_pf",
            .pf_gdn_scan => "pf_gdn_scan",
            .qs_fmt_quant_q8_1_f32 => "qs_fmt_quant_q8_1_f32",
        };
    }

    pub fn referenceName(self: KernelChoice) []const u8 {
        return switch (self) {
            .k_qsa_samp_topk => "quickgroup_rdna_sampling.qsaSampTopkRef",
            .k_qsa_topk => "quickgroup_rdna_attn.qsaTopkRef",
            .k_qsa_score => "quickgroup_rdna_attn.qsaScoreRef",
            .k_qsa_attn => "quickgroup_rdna_attn.qsaAttnRef",
            .k_qsa_combine => "quickgroup_rdna_attn.qsaCombineRef",
            .k_qsa_attn_pf => "quickgroup_rdna_attn.qsaAttnPfRef",
            .pf_gdn_scan => "quickgroup_rdna_recurrent.pfGdnScanRef",
            .qs_fmt_quant_q8_1_f32 => "quickformats.quantizeRow(.q8_1_f32)",
        };
    }
};

/// 24-byte host layout for `qs_fmt_quant_q8_1_f32` COv6 kernarg buffer (20 live bytes:
/// `[0..8) src_ptr`, `[8..16) out_ptr`, `[16..20) num_elems`, `[20..24) zero pad`).
pub const Q8_1F32QuantKernarg = extern struct {
    src_ptr: u64,
    out_ptr: u64,
    num_elems: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(Q8_1F32QuantKernarg) != 24) @compileError("Q8_1F32QuantKernarg size mismatch");
    if (@offsetOf(Q8_1F32QuantKernarg, "src_ptr") != 0) @compileError("src_ptr offset mismatch");
    if (@offsetOf(Q8_1F32QuantKernarg, "out_ptr") != 8) @compileError("out_ptr offset mismatch");
    if (@offsetOf(Q8_1F32QuantKernarg, "num_elems") != 16) @compileError("num_elems offset mismatch");
}

pub const ParityError = hsa.HsaError || error{
    ParityMismatch,
    PlantedWrongKernelPassed,
    InvalidQuantInput,
};

pub const AuditReport = struct {
    kernel: KernelChoice,
    cases_run: usize,
    hsaco_sha256: [64]u8,
    wrong_hsaco_sha256: [64]u8,
    inputs_sha256: [64]u8,
    expected_outputs_sha256: [64]u8,
    script_sha256: [64]u8,
    wrong_kernel_rejected: bool,
};

pub const RunConfig = struct {
    kernel: KernelChoice,
    chip: []const u8,
    hsaco_bytes: []const u8,
    expected_hsaco_sha256: []const u8,
    wrong_hsaco_bytes: []const u8,
    expected_wrong_hsaco_sha256: []const u8,
    script_bytes: []const u8,
    seed: u64 = DEFAULT_SEED,
    /// Optional verified `QST1` hardware transcendental oracle (defaults to IEEE f64 fallback
    /// for headless tests; live hardware runs supply captured `QST1` tables for 0-ULP parity).
    oracle: tt.UnaryOracle = tt.UnaryOracle.IEEE_FALLBACK,
    /// When true, run reduced-size cases (used by fast headless mock unit tests while keeping
    /// every edge class: V<512, V%4!=0 with B>1, ties, ±0, NaN, ±inf, subnormals, Q8_1 RNE ties).
    compact_cases: bool = false,
};

pub const openLiveHsaRuntime = hsa_runtime.openLiveHsaRuntime;

// ============================================================================
// Deterministic Test-Vector Generation & Hashing
// ============================================================================

fn hashU32Le(h: *std.crypto.hash.sha2.Sha256, v: u32) void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, v, .little);
    h.update(&buf);
}

fn fillRandomLogits(prng: *std.Random.DefaultPrng, dst: []f32) void {
    const r = prng.random();
    for (dst) |*slot| {
        const u = r.int(u32);
        // Scale to [-16, 16] with exact f32 bit patterns, injecting occasional subnormals and ±0.
        if ((u & 0x3FF) == 0) {
            slot.* = @bitCast(@as(u32, 0x0000_0000)); // +0.0
        } else if ((u & 0x3FF) == 1) {
            slot.* = @bitCast(@as(u32, 0x8000_0000)); // -0.0
        } else if ((u & 0x3FF) == 2) {
            slot.* = @bitCast(@as(u32, 0x0000_0001)); // min +subnormal
        } else {
            const centered: f32 = (@as(f32, @floatFromInt(u & 0xFFFF)) / 2048.0) - 16.0;
            slot.* = centered;
        }
    }
}

const TopkCaseSpec = struct {
    name: []const u8,
    V: u32,
    B: u32,
    kind: enum { specials, ties_and_specials, random },
};

fn buildTopkCaseInput(
    allocator: std.mem.Allocator,
    spec: TopkCaseSpec,
    prng: *std.Random.DefaultPrng,
) ![]f32 {
    const req = rdna_sampling.requiredLogitsElems(spec.V, spec.B);
    const logits = try allocator.alloc(f32, req);
    @memset(logits, 0.0);
    const v_usize: usize = @intCast(spec.V);
    const b_usize: usize = @intCast(spec.B);

    // Fill tail padding with +inf so any out-of-bounds read that leaks into selection is caught.
    for (b_usize * v_usize..req) |pi| {
        logits[pi] = @bitCast(@as(u32, 0x7F80_0000));
    }

    switch (spec.kind) {
        .specials => {
            const specials = [_]u32{
                0x0000_0000, // +0.0
                0x8000_0000, // -0.0
                0x7FC0_0000, // +qNaN
                0xFFC0_0001, // -qNaN payload 1
                0x7F80_0001, // +sNaN
                0xFF80_0000, // -inf
                0x7F80_0000, // +inf
                0x0000_0001, // +min subnormal
                0x8000_0001, // -min subnormal
                0x3F80_0000, // +1.0
                0xBF80_0000, // -1.0
            };
            for (0..b_usize) |b| {
                const row = logits[b * v_usize .. (b + 1) * v_usize];
                for (row, 0..) |*slot, i| {
                    if (i < specials.len) {
                        slot.* = @bitCast(specials[(i + b) % specials.len]);
                    } else {
                        slot.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 97)) - 48)) * 0.25;
                    }
                }
            }
        },
        .ties_and_specials => {
            for (0..b_usize) |b| {
                const row = logits[b * v_usize .. (b + 1) * v_usize];
                // Half the row ties at exactly 3.5f, plus +0/-0/NaNs/-inf/+inf.
                for (row, 0..) |*slot, i| {
                    if (i % 2 == 0) {
                        slot.* = 3.5;
                    } else if (i % 13 == 1) {
                        slot.* = @bitCast(@as(u32, 0x7FC0_0000 | @as(u32, @intCast(i & 0xFF))));
                    } else if (i % 13 == 3) {
                        slot.* = @bitCast(@as(u32, 0x0000_0000));
                    } else if (i % 13 == 5) {
                        slot.* = @bitCast(@as(u32, 0x8000_0000));
                    } else if (i % 13 == 7) {
                        slot.* = @bitCast(@as(u32, 0xFF80_0000));
                    } else {
                        slot.* = -2.0;
                    }
                }
                if (v_usize > 7) row[7] = @bitCast(@as(u32, 0x7F80_0000)); // +inf
            }
        },
        .random => {
            fillRandomLogits(prng, logits[0 .. b_usize * v_usize]);
        },
    }
    return logits;
}

fn dispatchAndCompareTopk(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    spec: TopkCaseSpec,
    logits: []const f32,
    want_idx: []const u32,
    want_val: []const f32,
    written: usize,
) ParityError!void {
    const b_usize: usize = @intCast(spec.B);
    const in_bytes = logits.len * @sizeOf(f32);
    const out_bytes = b_usize * rdna_sampling.ROW_OUT_BYTES;

    const d_in = try sess.allocCoarseZeroed(in_bytes);
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_in);
    const d_out = try sess.allocCoarseZeroed(out_bytes);
    defer if (!timed_out) sess.freeCoarse(d_out);

    @memcpy(d_in, std.mem.sliceAsBytes(logits));

    // Fill output buffer with canaries so untouched slots `V..511` when `V < 512` are verified.
    for (0..b_usize) |b| {
        const row_base = b * rdna_sampling.ROW_OUT_BYTES;
        const idx_u32: [*]align(1) u32 = @ptrCast(d_out[row_base .. row_base + 2048].ptr);
        const val_u32: [*]align(1) u32 = @ptrCast(d_out[row_base + 2048 .. row_base + 4096].ptr);
        for (0..rdna_sampling.TOPK) |s| {
            idx_u32[s] = CANARY_IDX;
            val_u32[s] = CANARY_VAL_BITS;
        }
    }

    const ka: rdna_sampling.QsaSampTopkKernarg = .{
        .logits_ptr = @intFromPtr(d_in.ptr),
        .out_buf_ptr = @intFromPtr(d_out.ptr),
        .vocab_size = spec.V,
        .batch_size = spec.B,
        .reserved_0 = 0,
        .reserved_1 = 0,
    };

    sess.dispatchSync(
        kernel,
        .{ .workgroups_x = spec.B, .workgroup_size_x = 1024 },
        std.mem.asBytes(&ka),
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out = true;
        return err;
    };

    _ = allocator;
    for (0..b_usize) |b| {
        const row_base = b * rdna_sampling.ROW_OUT_BYTES;
        const got_idx: [*]align(1) const u32 = @ptrCast(d_out[row_base .. row_base + 2048].ptr);
        const got_val_bits: [*]align(1) const u32 = @ptrCast(d_out[row_base + 2048 .. row_base + 4096].ptr);

        for (0..written) |s| {
            const wi = want_idx[b * rdna_sampling.TOPK + s];
            const wb: u32 = @bitCast(want_val[b * rdna_sampling.TOPK + s]);
            if (got_idx[s] != wi or got_val_bits[s] != wb) {
                return ParityError.ParityMismatch;
            }
        }
        // When V < 512, slots V..511 must remain untouched (canary intact).
        for (written..rdna_sampling.TOPK) |s| {
            if (got_idx[s] != CANARY_IDX or got_val_bits[s] != CANARY_VAL_BITS) {
                return ParityError.ParityMismatch;
            }
        }
    }
}

fn runTopkParity(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    cfg: RunConfig,
    good_kernel: hsa.KernelInfo,
    wrong_kernel: hsa.KernelInfo,
    inputs_hasher: *std.crypto.hash.sha2.Sha256,
    outputs_hasher: *std.crypto.hash.sha2.Sha256,
) ParityError!usize {
    const full_cases = [_]TopkCaseSpec{
        .{ .name = "short_v1_b1", .V = 1, .B = 1, .kind = .specials },
        .{ .name = "short_v17_b2_unaligned", .V = 17, .B = 2, .kind = .specials },
        .{ .name = "exact_512_b1", .V = 512, .B = 1, .kind = .specials },
        .{ .name = "edge_513_b2_unaligned", .V = 513, .B = 2, .kind = .ties_and_specials },
        .{ .name = "ties_and_specials_v2048_b2", .V = 2048, .B = 2, .kind = .ties_and_specials },
        .{ .name = "seeded_random_v8192_b4", .V = 8192, .B = 4, .kind = .random },
        .{ .name = "served_152064_b1", .V = 152064, .B = 1, .kind = .random },
        .{ .name = "served_248320_b1", .V = 248320, .B = 1, .kind = .random },
    };
    const compact_cases = [_]TopkCaseSpec{
        .{ .name = "short_v1_b1", .V = 1, .B = 1, .kind = .specials },
        .{ .name = "short_v17_b2_unaligned", .V = 17, .B = 2, .kind = .specials },
        .{ .name = "edge_513_b2_unaligned", .V = 513, .B = 2, .kind = .ties_and_specials },
        .{ .name = "seeded_random_v1024_b2", .V = 1024, .B = 2, .kind = .random },
    };
    const cases: []const TopkCaseSpec = if (cfg.compact_cases) &compact_cases else &full_cases;

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    var wrong_rejected = false;

    for (cases) |spec| {
        const logits = try buildTopkCaseInput(allocator, spec, &prng);
        defer allocator.free(logits);

        const out_slots = @as(usize, spec.B) * rdna_sampling.TOPK;
        const want_idx = try allocator.alloc(u32, out_slots);
        defer allocator.free(want_idx);
        const want_val = try allocator.alloc(f32, out_slots);
        defer allocator.free(want_val);
        @memset(want_idx, CANARY_IDX);
        for (want_val) |*v| v.* = @bitCast(CANARY_VAL_BITS);

        const written = rdna_sampling.qsaSampTopkRef(allocator, logits, spec.V, spec.B, want_idx, want_val) catch {
            return ParityError.InvalidDispatchGeometry;
        };

        // Accumulate exact input & expected output hashes.
        hashU32Le(inputs_hasher, spec.V);
        hashU32Le(inputs_hasher, spec.B);
        inputs_hasher.update(std.mem.sliceAsBytes(logits));

        hashU32Le(outputs_hasher, @intCast(written));
        outputs_hasher.update(std.mem.sliceAsBytes(want_idx));
        outputs_hasher.update(std.mem.sliceAsBytes(want_val));

        // 1. Real HSACO must match bit-for-bit on EVERY case.
        try dispatchAndCompareTopk(allocator, sess, good_kernel, spec, logits, want_idx, want_val, written);

        // 2. Planted wrong HSACO must fail comparison on at least one case.
        if (!wrong_rejected) {
            if (dispatchAndCompareTopk(allocator, sess, wrong_kernel, spec, logits, want_idx, want_val, written)) |_| {
                // Still matched on this case; keep checking remaining cases.
            } else |err| switch (err) {
                ParityError.ParityMismatch => wrong_rejected = true,
                else => return err,
            }
        }
    }

    if (!wrong_rejected) return ParityError.PlantedWrongKernelPassed;
    return cases.len;
}

const QsaTopkCaseSpec = struct {
    name: []const u8,
    pos0: u32,
    nrows: u32,
    ncols: u32,
    kind: enum { specials, ties_and_signed_zero, random },
};

fn buildQsaTopkCaseInput(
    allocator: std.mem.Allocator,
    spec: QsaTopkCaseSpec,
    stride: u32,
    prng: *std.Random.DefaultPrng,
) ![]f32 {
    const total = @as(usize, spec.nrows) * @as(usize, stride);
    const scores = try allocator.alloc(f32, total);
    @memset(scores, 0.0);
    const pos_zero: f32 = @bitCast(@as(u32, 0x0000_0000));
    const neg_zero: f32 = @bitCast(@as(u32, 0x8000_0000));
    const pos_inf: f32 = @bitCast(@as(u32, 0x7F80_0000));
    const neg_inf: f32 = @bitCast(@as(u32, 0xFF80_0000));
    const neg_sub: f32 = @bitCast(@as(u32, 0x8000_0001));
    const pos_sub: f32 = @bitCast(@as(u32, 0x0000_0001));

    for (0..spec.nrows) |r| {
        const nv: usize = @intCast((@as(u64, spec.pos0) + @as(u64, r) + 1) >> 2);
        const row = scores[r * @as(usize, stride) .. (r + 1) * @as(usize, stride)];
        // Fill masked/padding tail (`c >= nv`) with +inf so any OOB read leaks into selection.
        for (nv..@as(usize, stride)) |c| row[c] = pos_inf;

        switch (spec.kind) {
            .specials => {
                for (0..nv) |c| {
                    row[c] = @as(f32, @floatFromInt(@as(i32, @intCast(c % 131)) - 64)) * 0.25;
                }
                if (nv > 0) row[0] = neg_zero;
                if (nv > 1) row[1] = pos_zero;
                if (nv > 2) row[2] = pos_inf;
                if (nv > 3) row[3] = neg_inf;
                if (nv > 4) row[4] = neg_sub;
                if (nv > 5) row[5] = pos_sub;
            },
            .ties_and_signed_zero => {
                // Deliberate +0.0 vs -0.0 and multi-way tie boundary straddling the 512 cutoff.
                for (0..nv) |c| {
                    if (c < 200) {
                        row[c] = pos_zero;
                    } else if (c < 800) {
                        row[c] = neg_zero;
                    } else if ((c & 7) == 0) {
                        row[c] = 1.5;
                    } else {
                        row[c] = neg_sub;
                    }
                }
            },
            .random => {
                fillRandomLogits(prng, row[0..nv]);
            },
        }
    }
    return scores;
}

fn dispatchAndCompareQsaTopk(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    spec: QsaTopkCaseSpec,
    stride: u32,
    scores: []const f32,
    want_sel: []const u32,
) ParityError!void {
    const nrows_usize: usize = @intCast(spec.nrows);
    const in_bytes = scores.len * @sizeOf(f32);
    const out_bytes = nrows_usize * rdna_attn.ROW_SEL_BYTES;

    const d_in = try sess.allocCoarseZeroed(in_bytes);
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_in);
    const d_out = try sess.allocCoarseZeroed(out_bytes);
    defer if (!timed_out) sess.freeCoarse(d_out);

    @memcpy(d_in, std.mem.sliceAsBytes(scores));
    // Fill every output slot with CANARY_IDX so untouched Mode 0 tail [4..1024) and Mode 1/2 tail
    // [4 + n_live .. 1024) are verified untouched.
    const out_u32: [*]align(1) u32 = @ptrCast(d_out.ptr);
    for (0..nrows_usize * rdna_attn.ROW_SEL_STRIDE_U32) |i| out_u32[i] = CANARY_IDX;

    const ka: rdna_attn.QsaTopkKernarg = .{
        .scores_ptr = @intFromPtr(d_in.ptr),
        .sel_ptr = @intFromPtr(d_out.ptr),
        .pos0 = spec.pos0,
        .nrows = spec.nrows,
        .stride = stride,
        .ncols = spec.ncols,
    };

    sess.dispatchSync(
        kernel,
        .{ .workgroups_x = spec.nrows, .workgroup_size_x = 1024 },
        std.mem.asBytes(&ka),
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out = true;
        return err;
    };

    const got_u32: [*]align(1) const u32 = @ptrCast(d_out.ptr);
    for (0..nrows_usize) |r| {
        const base = r * rdna_attn.ROW_SEL_STRIDE_U32;
        const w_row = want_sel[base .. base + rdna_attn.ROW_SEL_STRIDE_U32];
        // Header words [0..4): n_live, nv, mode, threshold.
        for (0..rdna_attn.ROW_HEADER_U32) |h| {
            if (got_u32[base + h] != w_row[h]) return ParityError.ParityMismatch;
        }
        const n_live: usize = @intCast(w_row[0]);
        const mode: u32 = w_row[2];
        const written_end: usize = if (mode == 0) rdna_attn.ROW_HEADER_U32 else rdna_attn.ROW_HEADER_U32 + n_live;
        for (rdna_attn.ROW_HEADER_U32..written_end) |s| {
            if (got_u32[base + s] != w_row[s]) return ParityError.ParityMismatch;
        }
        for (written_end..rdna_attn.ROW_SEL_STRIDE_U32) |s| {
            if (got_u32[base + s] != CANARY_IDX) return ParityError.ParityMismatch;
        }
    }
}

fn runQsaTopkParity(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    cfg: RunConfig,
    good_kernel: hsa.KernelInfo,
    wrong_kernel: hsa.KernelInfo,
    inputs_hasher: *std.crypto.hash.sha2.Sha256,
    outputs_hasher: *std.crypto.hash.sha2.Sha256,
) ParityError!usize {
    const full_cases = [_]QsaTopkCaseSpec{
        // Mode 0 (nv <= 512): dense header-only, incl. nv = 0 and nv = 512 boundary.
        .{ .name = "mode0_dense_nv0_to_5", .pos0 = 0, .nrows = 4, .ncols = 64, .kind = .specials },
        .{ .name = "mode0_exact_512", .pos0 = 2047, .nrows = 1, .ncols = 512, .kind = .specials },
        // Mode 1 (nv > 512 && ncols <= 1024): bitonic crossing 512 -> 513 + ties & signed zero.
        .{ .name = "mode1_bitonic_cross_512_513", .pos0 = 2050, .nrows = 2, .ncols = 768, .kind = .specials },
        .{ .name = "mode1_bitonic_ties_1024", .pos0 = 3200, .nrows = 2, .ncols = 1024, .kind = .ties_and_signed_zero },
        // Mode 2 (ncols > 1024): radix select with +0/-0 tie boundary and larger random tables.
        .{ .name = "mode2_radix_ties_signed_zero", .pos0 = 4099, .nrows = 2, .ncols = 1028, .kind = .ties_and_signed_zero },
        .{ .name = "mode2_radix_random_4096", .pos0 = 12287, .nrows = 2, .ncols = 4096, .kind = .random },
    };
    const compact_cases = [_]QsaTopkCaseSpec{
        .{ .name = "mode0_dense_nv5", .pos0 = 19, .nrows = 2, .ncols = 64, .kind = .specials },
        .{ .name = "mode1_bitonic_cross_512_513", .pos0 = 2050, .nrows = 2, .ncols = 768, .kind = .ties_and_signed_zero },
        .{ .name = "mode2_radix_ties_signed_zero", .pos0 = 4099, .nrows = 2, .ncols = 1028, .kind = .ties_and_signed_zero },
    };
    const cases: []const QsaTopkCaseSpec = if (cfg.compact_cases) &compact_cases else &full_cases;

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    var wrong_rejected = false;

    for (cases) |spec| {
        const stride: u32 = @intCast(rdna_attn.requiredRowStride(spec.ncols));
        const scores = try buildQsaTopkCaseInput(allocator, spec, stride, &prng);
        defer allocator.free(scores);

        const sel_len = @as(usize, spec.nrows) * rdna_attn.ROW_SEL_STRIDE_U32;
        const want_sel = try allocator.alloc(u32, sel_len);
        defer allocator.free(want_sel);
        @memset(want_sel, CANARY_IDX);

        rdna_attn.qsaTopkRef(scores, want_sel, spec.pos0, spec.nrows, stride, spec.ncols) catch {
            return ParityError.InvalidDispatchGeometry;
        };

        hashU32Le(inputs_hasher, spec.pos0);
        hashU32Le(inputs_hasher, spec.nrows);
        hashU32Le(inputs_hasher, stride);
        hashU32Le(inputs_hasher, spec.ncols);
        inputs_hasher.update(std.mem.sliceAsBytes(scores));
        outputs_hasher.update(std.mem.sliceAsBytes(want_sel));

        try dispatchAndCompareQsaTopk(sess, good_kernel, spec, stride, scores, want_sel);

        if (!wrong_rejected) {
            if (dispatchAndCompareQsaTopk(sess, wrong_kernel, spec, stride, scores, want_sel)) |_| {
                // Still matched; continue checking remaining cases.
            } else |err| switch (err) {
                ParityError.ParityMismatch => wrong_rejected = true,
                else => return err,
            }
        }
    }

    if (!wrong_rejected) return ParityError.PlantedWrongKernelPassed;
    return cases.len;
}

const QsaScoreCaseSpec = struct {
    name: []const u8,
    pos0: u32,
    nrows: u32,
    nv_max: u32,
    stride: u32,
    kind: enum { edges_and_mask, tie_and_subnormal, random },
};

fn buildQsaScoreCaseInput(
    allocator: std.mem.Allocator,
    spec: QsaScoreCaseSpec,
    prng: *std.Random.DefaultPrng,
) !struct { iq: []f32, ip: []f16 } {
    const iq = try allocator.alloc(f32, @as(usize, spec.nrows) * rdna_attn.SCORE_Q_ROW_ELEMS);
    errdefer allocator.free(iq);
    const ip = try allocator.alloc(f16, @as(usize, spec.nv_max) * rdna_attn.SCORE_HEAD_DIM);
    errdefer allocator.free(ip);
    const rng = prng.random();

    switch (spec.kind) {
        .edges_and_mask => {
            for (iq, 0..) |*q, i| {
                q.* = switch (i % 7) {
                    0 => -1.0,
                    1 => 1.0,
                    2 => 0.0,
                    3 => @bitCast(@as(u32, 0x8000_0000)),
                    4 => 0.25,
                    5 => -0.5,
                    else => 0.75,
                };
            }
            for (0..spec.nv_max) |c| {
                for (0..rdna_attn.SCORE_HEAD_DIM) |d| {
                    ip[c * rdna_attn.SCORE_HEAD_DIM + d] = if (c == 0)
                        @as(f16, -1.0)
                    else if (c == 1)
                        @bitCast(@as(u16, 0x8000)) // -0.0
                    else if (c == 2 and d == 0)
                        @bitCast(@as(u16, 0x0001)) // +min f16 subnormal
                    else if (c == 2 and d == 1)
                        @bitCast(@as(u16, 0x8001)) // -min f16 subnormal
                    else if (c == 3 and d == 0)
                        @bitCast(@as(u16, 0x7e00)) // +qNaN f16 -> hwMaxZeroF32 => +0.0
                    else
                        @as(f16, @floatCast((rng.float(f32) * 2.0) - 1.0));
                }
            }
        },
        .tie_and_subnormal => {
            for (iq, 0..) |*q, i| {
                q.* = switch (i % 16) {
                    0 => @bitCast(@as(u32, 0x0000_0001)), // +min f32 subnormal
                    1 => @bitCast(@as(u32, 0x8000_0001)), // -min f32 subnormal
                    2 => @bitCast(@as(u32, 0x007f_ffff)), // +max f32 subnormal
                    else => (rng.float(f32) * 2.0) - 1.0,
                };
            }
            for (0..spec.nv_max) |c| {
                for (0..rdna_attn.SCORE_HEAD_DIM) |d| {
                    ip[c * rdna_attn.SCORE_HEAD_DIM + d] = switch (c % 4) {
                        0 => @as(f16, @floatCast((rng.float(f32) * 2.0) - 1.0)),
                        1 => @as(f16, 0.0), // exact tie at +0.0
                        2 => if ((d & 1) == 0)
                            @bitCast(@as(u16, 0x0001)) // +min f16 subnormal
                        else
                            @bitCast(@as(u16, 0x8001)), // -min f16 subnormal
                        else => @bitCast(@as(u16, 0x03ff)), // +max f16 subnormal
                    };
                }
            }
        },
        .random => {
            for (iq) |*q| q.* = (rng.float(f32) * 2.0) - 1.0;
            for (ip) |*k| k.* = @as(f16, @floatCast((rng.float(f32) * 2.0) - 1.0));
        },
    }
    return .{ .iq = iq, .ip = ip };
}

fn dispatchAndCompareQsaScore(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    spec: QsaScoreCaseSpec,
    iq: []const f32,
    ip: []const f16,
    want_scores: []const f32,
) ParityError!void {
    const iq_bytes = iq.len * @sizeOf(f32);
    const ip_bytes = ip.len * @sizeOf(f16);
    const out_bytes = want_scores.len * @sizeOf(f32);

    const d_iq = try sess.allocCoarseZeroed(iq_bytes);
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_iq);
    const d_ip = try sess.allocCoarseZeroed(ip_bytes);
    defer if (!timed_out) sess.freeCoarse(d_ip);
    const d_out = try sess.allocCoarseZeroed(out_bytes);
    defer if (!timed_out) sess.freeCoarse(d_out);

    @memcpy(d_iq, std.mem.sliceAsBytes(iq));
    @memcpy(d_ip, std.mem.sliceAsBytes(ip));
    const out_u32: [*]align(1) u32 = @ptrCast(d_out.ptr);
    for (0..want_scores.len) |i| out_u32[i] = CANARY_VAL_BITS;

    const ka: rdna_attn.QsaScoreKernarg = .{
        .iq_ptr = @intFromPtr(d_iq.ptr),
        .ip_ptr = @intFromPtr(d_ip.ptr),
        .scores_ptr = @intFromPtr(d_out.ptr),
        .pos0 = spec.pos0,
        .nrows = spec.nrows,
        .stride = spec.stride,
        .nv_max = spec.nv_max,
    };

    sess.dispatchSync(
        kernel,
        .{
            .workgroups_x = rdna_attn.scoreWorkgroupsX(spec.nv_max),
            .workgroup_size_x = rdna_attn.SCORE_WORKGROUP_SIZE,
        },
        std.mem.asBytes(&ka),
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out = true;
        return err;
    };

    const got_u32: [*]align(1) const u32 = @ptrCast(d_out.ptr);
    for (0..spec.nrows) |b| {
        const base = b * @as(usize, spec.stride);
        for (0..spec.nv_max) |c| {
            const want_bits: u32 = @bitCast(want_scores[base + c]);
            if (got_u32[base + c] != want_bits) return ParityError.ParityMismatch;
        }
        for (spec.nv_max..spec.stride) |c| {
            if (got_u32[base + c] != CANARY_VAL_BITS) return ParityError.ParityMismatch;
        }
    }
}

fn runQsaScoreParity(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    cfg: RunConfig,
    good_kernel: hsa.KernelInfo,
    wrong_kernel: hsa.KernelInfo,
    inputs_hasher: *std.crypto.hash.sha2.Sha256,
    outputs_hasher: *std.crypto.hash.sha2.Sha256,
) ParityError!usize {
    const full_cases = [_]QsaScoreCaseSpec{
        .{ .name = "masked_nv0_to_4_edges", .pos0 = 0, .nrows = 4, .nv_max = 8, .stride = 16, .kind = .edges_and_mask },
        .{ .name = "boundary_cross_nv131_nrows4", .pos0 = 4 * 131 - 4, .nrows = 4, .nv_max = 131, .stride = 192, .kind = .edges_and_mask },
        .{ .name = "tie_subnormal_nv600_nrows8", .pos0 = 4 * 600 - 8, .nrows = 8, .nv_max = 600, .stride = 640, .kind = .tie_and_subnormal },
        .{ .name = "random_nv1025_nrows4", .pos0 = 4 * 1025 - 4, .nrows = 4, .nv_max = 1025, .stride = 1088, .kind = .random },
    };
    const compact_cases = [_]QsaScoreCaseSpec{
        // pos0=13, nrows=4 -> r=13..16 -> nv_b=3,3,4,4: all four edge keys (0=-1, 1=-0, 2=subnorm, 3=qNaN)
        // are visible on rows 2..3 while blocks 3..7 / 4..7 exercise the -inf causal mask and tail canaries.
        .{ .name = "masked_nv3_to_4_edges", .pos0 = 13, .nrows = 4, .nv_max = 8, .stride = 16, .kind = .edges_and_mask },
        .{ .name = "boundary_cross_nv131_nrows2", .pos0 = 4 * 131 - 2, .nrows = 2, .nv_max = 131, .stride = 140, .kind = .tie_and_subnormal },
        .{ .name = "random_nv257_nrows2", .pos0 = 4 * 257 - 2, .nrows = 2, .nv_max = 257, .stride = 264, .kind = .random },
    };
    const cases: []const QsaScoreCaseSpec = if (cfg.compact_cases) &compact_cases else &full_cases;

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    var wrong_rejected = false;

    for (cases) |spec| {
        const inp = try buildQsaScoreCaseInput(allocator, spec, &prng);
        defer allocator.free(inp.iq);
        defer allocator.free(inp.ip);

        const want_scores = try allocator.alloc(f32, @as(usize, spec.nrows) * @as(usize, spec.stride));
        defer allocator.free(want_scores);
        for (want_scores) |*s| s.* = @bitCast(CANARY_VAL_BITS);

        rdna_attn.qsaScoreRef(inp.iq, inp.ip, want_scores, spec.pos0, spec.nrows, spec.stride, spec.nv_max) catch {
            return ParityError.InvalidDispatchGeometry;
        };

        hashU32Le(inputs_hasher, spec.pos0);
        hashU32Le(inputs_hasher, spec.nrows);
        hashU32Le(inputs_hasher, spec.stride);
        hashU32Le(inputs_hasher, spec.nv_max);
        inputs_hasher.update(std.mem.sliceAsBytes(inp.iq));
        inputs_hasher.update(std.mem.sliceAsBytes(inp.ip));
        outputs_hasher.update(std.mem.sliceAsBytes(want_scores));

        try dispatchAndCompareQsaScore(sess, good_kernel, spec, inp.iq, inp.ip, want_scores);

        if (!wrong_rejected) {
            if (dispatchAndCompareQsaScore(sess, wrong_kernel, spec, inp.iq, inp.ip, want_scores)) |_| {
                // Still matched; continue checking remaining cases.
            } else |err| switch (err) {
                ParityError.ParityMismatch => wrong_rejected = true,
                else => return err,
            }
        }
    }

    if (!wrong_rejected) return ParityError.PlantedWrongKernelPassed;
    return cases.len;
}

const Q8CaseSpec = struct {
    name: []const u8,
    num_elems: u32,
    kind: enum { all_zero, edges_and_ties, random },
};

fn buildQ8CaseInput(
    allocator: std.mem.Allocator,
    spec: Q8CaseSpec,
    prng: *std.Random.DefaultPrng,
) ![]f32 {
    const src = try allocator.alloc(f32, spec.num_elems);
    @memset(src, 0.0);
    switch (spec.kind) {
        .all_zero => {},
        .edges_and_ties => {
            // Block 0: constant negative
            for (0..32) |i| src[i] = -3.25;
            // Block 1: exact RNE half-way ties (amax=127 -> inv=1, so 0.5->0, 1.5->2, 2.5->2, -1.5->-2, -2.5->-2)
            if (src.len >= 64) {
                src[32] = 127.0;
                src[33] = 0.5;
                src[34] = 1.5;
                src[35] = 2.5;
                src[36] = 3.5;
                src[37] = -0.5;
                src[38] = -1.5;
                src[39] = -2.5;
                src[40] = -127.0;
            }
            // Block 2: small normal floats (1.0e-35 -> d ~ 7.87e-38 > FLT_MIN, well inside the
            // agreed normal-range policy where quickformats.quantizeRow(.q8_1_f32) and
            // ROCm/plasm pf_quant_q8_1 agree bit-for-bit without FTZ/inv_amax overflow divergence).
            if (src.len >= 96) {
                for (64..96) |i| src[i] = if (i % 2 == 0) 1.0e-35 else -1.0e-35;
            }
            // Block 3: finite mixed-sign / signed-zero edge values (stays strictly inside the
            // agreed range where quickformats.quantizeRow(.q8_1_f32) and ROCm/plasm pf_quant_q8_1
            // agree bit-for-bit; NaN/Inf lanes are excluded because pf_quant_q8_1 does not sanitize).
            if (src.len >= 128) {
                src[96] = @bitCast(@as(u32, 0x0000_0000)); // +0.0
                src[97] = @bitCast(@as(u32, 0x8000_0000)); // -0.0
                src[98] = 4.0;
                src[99] = -2.0;
                src[100] = -4.0;
                src[101] = 0.125;
            }
        },
        .random => fillRandomLogits(prng, src),
    }
    return src;
}

fn dispatchAndCompareQ8(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    num_elems: u32,
    src: []const f32,
    want_out: []const u8,
) ParityError!void {
    const geom = kg_formats.launchGeometryQ8_1F32(num_elems);
    const d_in = try sess.allocCoarseZeroed(src.len * @sizeOf(f32));
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_in);
    const d_out = try sess.allocCoarseZeroed(want_out.len);
    defer if (!timed_out) sess.freeCoarse(d_out);

    @memcpy(d_in, std.mem.sliceAsBytes(src));
    @memset(d_out, 0xCC);

    const ka: Q8_1F32QuantKernarg = .{
        .src_ptr = @intFromPtr(d_in.ptr),
        .out_ptr = @intFromPtr(d_out.ptr),
        .num_elems = num_elems,
        .pad = 0,
    };

    // Pass exact 20 live kernarg bytes matching COv6 `kernarg_segment_size: 20`.
    sess.dispatchSync(
        kernel,
        .{ .workgroups_x = geom.grid_x, .workgroup_size_x = @intCast(geom.tg_x) },
        std.mem.asBytes(&ka)[0..20],
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out = true;
        return err;
    };

    if (!std.mem.eql(u8, d_out, want_out)) {
        return ParityError.ParityMismatch;
    }
}

const Q8_FULL_CASES = [_]Q8CaseSpec{
    .{ .name = "all_zero_32", .num_elems = 32, .kind = .all_zero },
    .{ .name = "edges_ties_small_normal_128", .num_elems = 128, .kind = .edges_and_ties },
    .{ .name = "seeded_random_4096", .num_elems = 4096, .kind = .random },
    .{ .name = "seeded_random_262144", .num_elems = 262144, .kind = .random },
};
const Q8_COMPACT_CASES = [_]Q8CaseSpec{
    .{ .name = "all_zero_32", .num_elems = 32, .kind = .all_zero },
    .{ .name = "edges_ties_small_normal_128", .num_elems = 128, .kind = .edges_and_ties },
    .{ .name = "seeded_random_256", .num_elems = 256, .kind = .random },
};

fn runQ8Parity(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    cfg: RunConfig,
    good_kernel: hsa.KernelInfo,
    wrong_kernel: hsa.KernelInfo,
    inputs_hasher: *std.crypto.hash.sha2.Sha256,
    outputs_hasher: *std.crypto.hash.sha2.Sha256,
) ParityError!usize {
    const cases: []const Q8CaseSpec = if (cfg.compact_cases) &Q8_COMPACT_CASES else &Q8_FULL_CASES;

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    var wrong_rejected = false;

    for (cases) |spec| {
        if ((spec.num_elems % 32) != 0) return ParityError.InvalidQuantInput;
        const src = try buildQ8CaseInput(allocator, spec, &prng);
        defer allocator.free(src);

        const out_bytes = (@as(usize, spec.num_elems) / 32) * 40;
        const want_out = try allocator.alloc(u8, out_bytes);
        defer allocator.free(want_out);
        const written_bytes = qf.quantizeRow(.q8_1_f32, src, want_out) catch return ParityError.InvalidQuantInput;
        if (written_bytes != out_bytes) return ParityError.InvalidQuantInput;

        hashU32Le(inputs_hasher, spec.num_elems);
        inputs_hasher.update(std.mem.sliceAsBytes(src));
        outputs_hasher.update(want_out);

        // 1. Real HSACO must match bit-for-bit on EVERY case.
        try dispatchAndCompareQ8(sess, good_kernel, spec.num_elems, src, want_out);

        // 2. Planted wrong HSACO must fail comparison on at least one case.
        if (!wrong_rejected) {
            if (dispatchAndCompareQ8(sess, wrong_kernel, spec.num_elems, src, want_out)) |_| {
                // Still matched; continue checking remaining cases.
            } else |err| switch (err) {
                ParityError.ParityMismatch => wrong_rejected = true,
                else => return err,
            }
        }
    }

    if (!wrong_rejected) return ParityError.PlantedWrongKernelPassed;
    return cases.len;
}

const QsaAttnCaseSpec = struct {
    name: []const u8,
    pos0: u32,
    nrows: u32,
};

fn buildQsaAttnInputs(
    allocator: std.mem.Allocator,
    spec: QsaAttnCaseSpec,
    prng: *std.Random.DefaultPrng,
) !struct { q: []f32, k: []f32, v: []f32, gate: []f32, sel: []u32, scale: f32 } {
    const r = prng.random();
    const nrows: usize = @intCast(spec.nrows);
    const kv_slots: usize = @intCast(spec.pos0 + spec.nrows);
    const q = try allocator.alloc(f32, nrows * rdna_attn.ATTN_Q_ROW_ELEMS);
    errdefer allocator.free(q);
    const k = try allocator.alloc(f32, kv_slots * rdna_attn.ATTN_KV_ROW_ELEMS);
    errdefer allocator.free(k);
    const v = try allocator.alloc(f32, kv_slots * rdna_attn.ATTN_KV_ROW_ELEMS);
    errdefer allocator.free(v);
    const gate = try allocator.alloc(f32, nrows * rdna_attn.ATTN_Q_ROW_ELEMS);
    errdefer allocator.free(gate);
    const sel = try allocator.alloc(u32, nrows * rdna_attn.ROW_SEL_STRIDE_U32);
    errdefer allocator.free(sel);

    for (q) |*x| x.* = (r.float(f32) - 0.5) * 0.5;
    for (k) |*x| x.* = (r.float(f32) - 0.5) * 0.5;
    for (v) |*x| x.* = (r.float(f32) - 0.5) * 0.5;
    for (gate) |*x| x.* = (r.float(f32) - 0.5) * 3.0;
    @memset(sel, 0);
    for (0..nrows) |row| {
        const pos = spec.pos0 + @as(u32, @intCast(row));
        const nv = (pos + 1) >> 2;
        const srow = sel[row * rdna_attn.ROW_SEL_STRIDE_U32 ..][0..rdna_attn.ROW_SEL_STRIDE_U32];
        srow[0] = @min(nv, rdna_attn.TOPK);
        srow[1] = nv;
        srow[2] = if (nv <= rdna_attn.TOPK) 0 else 1;
        if (nv > rdna_attn.TOPK) {
            for (0..rdna_attn.TOPK) |bi| srow[rdna_attn.ROW_HEADER_U32 + bi] = @intCast(bi + (nv - rdna_attn.TOPK));
        }
    }
    return .{
        .q = q,
        .k = k,
        .v = v,
        .gate = gate,
        .sel = sel,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(rdna_attn.ATTN_HEAD_DIM))),
    };
}

fn dispatchAndCompareQsaAttn(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    spec: QsaAttnCaseSpec,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    sel: []const u32,
    scale: f32,
    want_o: []const f32,
    want_ml: []const f32,
) ParityError!void {
    const d_q = try sess.allocCoarseZeroed(q.len * @sizeOf(f32));
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_q);
    const d_k = try sess.allocCoarseZeroed(k.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_k);
    const d_v = try sess.allocCoarseZeroed(v.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_v);
    const d_sel = try sess.allocCoarseZeroed(sel.len * @sizeOf(u32));
    defer if (!timed_out) sess.freeCoarse(d_sel);
    const d_po = try sess.allocCoarseZeroed(want_o.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_po);
    const d_pml = try sess.allocCoarseZeroed(want_ml.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_pml);

    @memcpy(d_q, std.mem.sliceAsBytes(q));
    @memcpy(d_k, std.mem.sliceAsBytes(k));
    @memcpy(d_v, std.mem.sliceAsBytes(v));
    @memcpy(d_sel, std.mem.sliceAsBytes(sel));
    const po_u32: [*]align(1) u32 = @ptrCast(d_po.ptr);
    const pml_u32: [*]align(1) u32 = @ptrCast(d_pml.ptr);
    for (0..want_o.len) |i| po_u32[i] = CANARY_VAL_BITS;
    for (0..want_ml.len) |i| pml_u32[i] = CANARY_VAL_BITS;

    const ka: rdna_attn.QsaAttnKernarg = .{
        .q_ptr = @intFromPtr(d_q.ptr),
        .k_cache_ptr = @intFromPtr(d_k.ptr),
        .v_cache_ptr = @intFromPtr(d_v.ptr),
        .sel_ptr = @intFromPtr(d_sel.ptr),
        .part_o_ptr = @intFromPtr(d_po.ptr),
        .part_ml_ptr = @intFromPtr(d_pml.ptr),
        .pos0 = spec.pos0,
        .nrows = spec.nrows,
        .scale = scale,
    };

    sess.dispatchSync(
        kernel,
        .{
            .workgroups_x = spec.nrows * @as(u32, rdna_attn.ATTN_KV_HEADS * rdna_attn.ATTN_MAX_CHUNKS),
            .workgroup_size_x = rdna_attn.ATTN_WORKGROUP_SIZE,
        },
        std.mem.asBytes(&ka),
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out = true;
        return err;
    };

    for (0..want_o.len) |i| {
        if (po_u32[i] != @as(u32, @bitCast(want_o[i]))) return ParityError.ParityMismatch;
    }
    for (0..want_ml.len) |i| {
        if (pml_u32[i] != @as(u32, @bitCast(want_ml[i]))) return ParityError.ParityMismatch;
    }
}

fn runQsaAttnParity(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    cfg: RunConfig,
    good_kernel: hsa.KernelInfo,
    wrong_kernel: hsa.KernelInfo,
    inputs_hasher: *std.crypto.hash.sha2.Sha256,
    outputs_hasher: *std.crypto.hash.sha2.Sha256,
) ParityError!usize {
    const cases = if (cfg.compact_cases)
        &[_]QsaAttnCaseSpec{
            .{ .name = "dense_1chunk", .pos0 = 10, .nrows = 2 },
            .{ .name = "sparse_tail_33chunks", .pos0 = 2100, .nrows = 1 },
        }
    else
        &[_]QsaAttnCaseSpec{
            .{ .name = "dense_1chunk", .pos0 = 10, .nrows = 2 },
            .{ .name = "dense_3chunks", .pos0 = 130, .nrows = 2 },
            .{ .name = "sparse_tail_33chunks", .pos0 = 2100, .nrows = 2 },
        };

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    var wrong_rejected = false;
    for (cases) |spec| {
        const inp = try buildQsaAttnInputs(allocator, spec, &prng);
        defer {
            allocator.free(inp.q);
            allocator.free(inp.k);
            allocator.free(inp.v);
            allocator.free(inp.gate);
            allocator.free(inp.sel);
        }
        const nrows: usize = @intCast(spec.nrows);
        const want_o = try allocator.alloc(f32, nrows * rdna_attn.ATTN_Q_HEADS * rdna_attn.ATTN_MAX_CHUNKS * rdna_attn.ATTN_HEAD_DIM);
        defer allocator.free(want_o);
        const want_ml = try allocator.alloc(f32, nrows * rdna_attn.ATTN_Q_HEADS * rdna_attn.ATTN_MAX_CHUNKS * 2);
        defer allocator.free(want_ml);
        for (want_o) |*x| x.* = @bitCast(CANARY_VAL_BITS);
        for (want_ml) |*x| x.* = @bitCast(CANARY_VAL_BITS);

        rdna_attn.qsaAttnRef(inp.q, inp.k, inp.v, inp.sel, want_o, want_ml, spec.pos0, spec.nrows, inp.scale, cfg.oracle) catch {
            return ParityError.InvalidDispatchGeometry;
        };

        hashU32Le(inputs_hasher, spec.pos0);
        hashU32Le(inputs_hasher, spec.nrows);
        inputs_hasher.update(std.mem.sliceAsBytes(inp.q));
        inputs_hasher.update(std.mem.sliceAsBytes(inp.sel));
        outputs_hasher.update(std.mem.sliceAsBytes(want_o));
        outputs_hasher.update(std.mem.sliceAsBytes(want_ml));

        try dispatchAndCompareQsaAttn(sess, good_kernel, spec, inp.q, inp.k, inp.v, inp.sel, inp.scale, want_o, want_ml);
        if (!wrong_rejected) {
            if (dispatchAndCompareQsaAttn(sess, wrong_kernel, spec, inp.q, inp.k, inp.v, inp.sel, inp.scale, want_o, want_ml)) |_| {} else |err| switch (err) {
                ParityError.ParityMismatch => wrong_rejected = true,
                else => return err,
            }
        }
    }
    if (!wrong_rejected) return ParityError.PlantedWrongKernelPassed;
    return cases.len;
}

fn dispatchAndCompareQsaCombine(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    spec: QsaAttnCaseSpec,
    gate: []const f32,
    part_o: []const f32,
    part_ml: []const f32,
    want_out: []const f32,
) ParityError!void {
    const d_out = try sess.allocCoarseZeroed(want_out.len * @sizeOf(f32));
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_out);
    const d_gate = try sess.allocCoarseZeroed(gate.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_gate);
    const d_po = try sess.allocCoarseZeroed(part_o.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_po);
    const d_pml = try sess.allocCoarseZeroed(part_ml.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_pml);

    @memcpy(d_gate, std.mem.sliceAsBytes(gate));
    @memcpy(d_po, std.mem.sliceAsBytes(part_o));
    @memcpy(d_pml, std.mem.sliceAsBytes(part_ml));

    const ka: rdna_attn.QsaCombineKernarg = .{
        .out_ptr = @intFromPtr(d_out.ptr),
        .gate_ptr = @intFromPtr(d_gate.ptr),
        .part_o_ptr = @intFromPtr(d_po.ptr),
        .part_ml_ptr = @intFromPtr(d_pml.ptr),
        .pos0 = spec.pos0,
        .nrows = spec.nrows,
    };

    sess.dispatchSync(
        kernel,
        .{
            .workgroups_x = spec.nrows * @as(u32, rdna_attn.ATTN_Q_HEADS),
            .workgroup_size_x = rdna_attn.COMBINE_WORKGROUP_SIZE,
        },
        std.mem.asBytes(&ka),
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out = true;
        return err;
    };

    const got_u32: [*]align(1) const u32 = @ptrCast(d_out.ptr);
    for (0..want_out.len) |i| {
        if (got_u32[i] != @as(u32, @bitCast(want_out[i]))) return ParityError.ParityMismatch;
    }
}

fn runQsaCombineParity(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    cfg: RunConfig,
    good_kernel: hsa.KernelInfo,
    wrong_kernel: hsa.KernelInfo,
    inputs_hasher: *std.crypto.hash.sha2.Sha256,
    outputs_hasher: *std.crypto.hash.sha2.Sha256,
) ParityError!usize {
    const cases = if (cfg.compact_cases)
        &[_]QsaAttnCaseSpec{
            .{ .name = "dense_1chunk", .pos0 = 10, .nrows = 2 },
            .{ .name = "sparse_tail_33chunks", .pos0 = 2100, .nrows = 1 },
        }
    else
        &[_]QsaAttnCaseSpec{
            .{ .name = "dense_1chunk", .pos0 = 10, .nrows = 2 },
            .{ .name = "dense_3chunks", .pos0 = 130, .nrows = 2 },
            .{ .name = "sparse_tail_33chunks", .pos0 = 2100, .nrows = 2 },
        };

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    var wrong_rejected = false;
    for (cases) |spec| {
        const inp = try buildQsaAttnInputs(allocator, spec, &prng);
        defer {
            allocator.free(inp.q);
            allocator.free(inp.k);
            allocator.free(inp.v);
            allocator.free(inp.gate);
            allocator.free(inp.sel);
        }
        const nrows: usize = @intCast(spec.nrows);
        const part_o = try allocator.alloc(f32, nrows * rdna_attn.ATTN_Q_HEADS * rdna_attn.ATTN_MAX_CHUNKS * rdna_attn.ATTN_HEAD_DIM);
        defer allocator.free(part_o);
        const part_ml = try allocator.alloc(f32, nrows * rdna_attn.ATTN_Q_HEADS * rdna_attn.ATTN_MAX_CHUNKS * 2);
        defer allocator.free(part_ml);
        @memset(part_o, 0.0);
        @memset(part_ml, 0.0);

        rdna_attn.qsaAttnRef(inp.q, inp.k, inp.v, inp.sel, part_o, part_ml, spec.pos0, spec.nrows, inp.scale, cfg.oracle) catch {
            return ParityError.InvalidDispatchGeometry;
        };
        const want_out = try allocator.alloc(f32, nrows * rdna_attn.ATTN_Q_ROW_ELEMS);
        defer allocator.free(want_out);
        rdna_attn.qsaCombineRef(want_out, inp.gate, part_o, part_ml, spec.pos0, spec.nrows, cfg.oracle) catch {
            return ParityError.InvalidDispatchGeometry;
        };

        hashU32Le(inputs_hasher, spec.pos0);
        hashU32Le(inputs_hasher, spec.nrows);
        inputs_hasher.update(std.mem.sliceAsBytes(inp.gate));
        inputs_hasher.update(std.mem.sliceAsBytes(part_ml));
        outputs_hasher.update(std.mem.sliceAsBytes(want_out));

        try dispatchAndCompareQsaCombine(sess, good_kernel, spec, inp.gate, part_o, part_ml, want_out);
        if (!wrong_rejected) {
            if (dispatchAndCompareQsaCombine(sess, wrong_kernel, spec, inp.gate, part_o, part_ml, want_out)) |_| {} else |err| switch (err) {
                ParityError.ParityMismatch => wrong_rejected = true,
                else => return err,
            }
        }
    }
    if (!wrong_rejected) return ParityError.PlantedWrongKernelPassed;
    return cases.len;
}

fn dispatchAndCompareQsaAttnPf(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    spec: QsaAttnCaseSpec,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    gate: []const f32,
    sel: []const u32,
    scale: f32,
    want_out: []const f32,
) ParityError!void {
    const d_out = try sess.allocCoarseZeroed(want_out.len * @sizeOf(f32));
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_out);
    const d_q = try sess.allocCoarseZeroed(q.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_q);
    const d_k = try sess.allocCoarseZeroed(k.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_k);
    const d_v = try sess.allocCoarseZeroed(v.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_v);
    const d_gate = try sess.allocCoarseZeroed(gate.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_gate);
    const d_sel = try sess.allocCoarseZeroed(sel.len * @sizeOf(u32));
    defer if (!timed_out) sess.freeCoarse(d_sel);

    @memcpy(d_q, std.mem.sliceAsBytes(q));
    @memcpy(d_k, std.mem.sliceAsBytes(k));
    @memcpy(d_v, std.mem.sliceAsBytes(v));
    @memcpy(d_gate, std.mem.sliceAsBytes(gate));
    @memcpy(d_sel, std.mem.sliceAsBytes(sel));

    const ka: rdna_attn.QsaAttnPfKernarg = .{
        .out_ptr = @intFromPtr(d_out.ptr),
        .q_ptr = @intFromPtr(d_q.ptr),
        .k_cache_ptr = @intFromPtr(d_k.ptr),
        .v_cache_ptr = @intFromPtr(d_v.ptr),
        .gate_ptr = @intFromPtr(d_gate.ptr),
        .sel_ptr = @intFromPtr(d_sel.ptr),
        .pos0 = spec.pos0,
        .nrows = spec.nrows,
        .scale = scale,
    };

    sess.dispatchSync(
        kernel,
        .{
            .workgroups_x = spec.nrows * @as(u32, rdna_attn.ATTN_KV_HEADS),
            .workgroup_size_x = rdna_attn.ATTN_WORKGROUP_SIZE,
        },
        std.mem.asBytes(&ka),
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out = true;
        return err;
    };

    const got_u32: [*]align(1) const u32 = @ptrCast(d_out.ptr);
    for (0..want_out.len) |i| {
        if (got_u32[i] != @as(u32, @bitCast(want_out[i]))) return ParityError.ParityMismatch;
    }
}

fn runQsaAttnPfParity(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    cfg: RunConfig,
    good_kernel: hsa.KernelInfo,
    wrong_kernel: hsa.KernelInfo,
    inputs_hasher: *std.crypto.hash.sha2.Sha256,
    outputs_hasher: *std.crypto.hash.sha2.Sha256,
) ParityError!usize {
    const cases = if (cfg.compact_cases)
        &[_]QsaAttnCaseSpec{
            .{ .name = "dense_1chunk", .pos0 = 10, .nrows = 2 },
            .{ .name = "sparse_tail", .pos0 = 2100, .nrows = 1 },
        }
    else
        &[_]QsaAttnCaseSpec{
            .{ .name = "dense_1chunk", .pos0 = 10, .nrows = 2 },
            .{ .name = "dense_3chunks", .pos0 = 130, .nrows = 2 },
            .{ .name = "sparse_tail", .pos0 = 2100, .nrows = 2 },
        };

    var prng = std.Random.DefaultPrng.init(cfg.seed);
    var wrong_rejected = false;
    for (cases) |spec| {
        const inp = try buildQsaAttnInputs(allocator, spec, &prng);
        defer {
            allocator.free(inp.q);
            allocator.free(inp.k);
            allocator.free(inp.v);
            allocator.free(inp.gate);
            allocator.free(inp.sel);
        }
        const want_out = try allocator.alloc(f32, @as(usize, spec.nrows) * rdna_attn.ATTN_Q_ROW_ELEMS);
        defer allocator.free(want_out);

        rdna_attn.qsaAttnPfRef(want_out, inp.q, inp.k, inp.v, inp.gate, inp.sel, spec.pos0, spec.nrows, inp.scale, cfg.oracle) catch {
            return ParityError.InvalidDispatchGeometry;
        };

        hashU32Le(inputs_hasher, spec.pos0);
        hashU32Le(inputs_hasher, spec.nrows);
        inputs_hasher.update(std.mem.sliceAsBytes(inp.q));
        inputs_hasher.update(std.mem.sliceAsBytes(inp.gate));
        outputs_hasher.update(std.mem.sliceAsBytes(want_out));

        try dispatchAndCompareQsaAttnPf(sess, good_kernel, spec, inp.q, inp.k, inp.v, inp.gate, inp.sel, inp.scale, want_out);
        if (!wrong_rejected) {
            if (dispatchAndCompareQsaAttnPf(sess, wrong_kernel, spec, inp.q, inp.k, inp.v, inp.gate, inp.sel, inp.scale, want_out)) |_| {} else |err| switch (err) {
                ParityError.ParityMismatch => wrong_rejected = true,
                else => return err,
            }
        }
    }
    if (!wrong_rejected) return ParityError.PlantedWrongKernelPassed;
    return cases.len;
}

fn dispatchAndComparePfGdnScan(
    sess: *const hsa.HsaSession,
    kernel: hsa.KernelInfo,
    n_tok: u32,
    qkv_in: []const f32,
    ba: []const f32,
    state_in: []const f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    want_qkv: []const f32,
    want_state: []const f32,
) ParityError!void {
    const d_qkv = try sess.allocCoarseZeroed(qkv_in.len * @sizeOf(f32));
    var timed_out = false;
    defer if (!timed_out) sess.freeCoarse(d_qkv);
    const d_ba = try sess.allocCoarseZeroed(ba.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_ba);
    const d_state = try sess.allocCoarseZeroed(state_in.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_state);
    const d_dt = try sess.allocCoarseZeroed(dt_bias.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_dt);
    const d_a = try sess.allocCoarseZeroed(ssm_a.len * @sizeOf(f32));
    defer if (!timed_out) sess.freeCoarse(d_a);

    @memcpy(d_qkv, std.mem.sliceAsBytes(qkv_in));
    @memcpy(d_ba, std.mem.sliceAsBytes(ba));
    @memcpy(d_state, std.mem.sliceAsBytes(state_in));
    @memcpy(d_dt, std.mem.sliceAsBytes(dt_bias));
    @memcpy(d_a, std.mem.sliceAsBytes(ssm_a));

    const ka: rdna_recurrent.PfGdnScanKernarg = .{
        .out_q8_ptr = 0,
        .qkv_conv_ptr = @intFromPtr(d_qkv.ptr),
        .z_ptr = 0,
        .ba_ptr = @intFromPtr(d_ba.ptr),
        .state_ptr = @intFromPtr(d_state.ptr),
        .dt_bias_ptr = @intFromPtr(d_dt.ptr),
        .ssm_a_ptr = @intFromPtr(d_a.ptr),
        .ssm_norm_ptr = 0,
        .n_tok = n_tok,
    };

    sess.dispatchSync(
        kernel,
        .{
            .workgroups_x = rdna_recurrent.WORKGROUPS_X,
            .workgroup_size_x = rdna_recurrent.WORKGROUP_SIZE,
        },
        std.mem.asBytes(&ka),
        DISPATCH_TIMEOUT_NS,
    ) catch |err| {
        if (err == hsa.HsaError.DispatchTimeout) timed_out = true;
        return err;
    };

    const got_qkv: [*]align(1) const u32 = @ptrCast(d_qkv.ptr);
    const got_state: [*]align(1) const u32 = @ptrCast(d_state.ptr);
    for (0..want_qkv.len) |i| {
        if (got_qkv[i] != @as(u32, @bitCast(want_qkv[i]))) return ParityError.ParityMismatch;
    }
    for (0..want_state.len) |i| {
        if (got_state[i] != @as(u32, @bitCast(want_state[i]))) return ParityError.ParityMismatch;
    }
}

fn runPfGdnScanParity(
    allocator: std.mem.Allocator,
    sess: *const hsa.HsaSession,
    cfg: RunConfig,
    good_kernel: hsa.KernelInfo,
    wrong_kernel: hsa.KernelInfo,
    inputs_hasher: *std.crypto.hash.sha2.Sha256,
    outputs_hasher: *std.crypto.hash.sha2.Sha256,
) ParityError!usize {
    const n_tok_cases: []const u32 = if (cfg.compact_cases) &.{ 1, 17 } else &.{ 1, 16, 19 };
    var prng = std.Random.DefaultPrng.init(cfg.seed);
    const r = prng.random();
    var wrong_rejected = false;

    for (n_tok_cases) |n_tok| {
        const padded = rdna_recurrent.requiredQkvRows(n_tok);
        const qkv_in = try allocator.alloc(f32, padded * rdna_recurrent.QKV_ROW_ELEMS);
        defer allocator.free(qkv_in);
        const ba = try allocator.alloc(f32, @as(usize, n_tok) * rdna_recurrent.BA_ROW_ELEMS);
        defer allocator.free(ba);
        const state_in = try allocator.alloc(f32, rdna_recurrent.STATE_ELEMS);
        defer allocator.free(state_in);
        var dt_bias: [rdna_recurrent.V_HEADS]f32 = undefined;
        var ssm_a: [rdna_recurrent.V_HEADS]f32 = undefined;

        for (qkv_in) |*x| x.* = @bitCast(CANARY_VAL_BITS);
        for (0..@as(usize, n_tok)) |t| {
            for (qkv_in[t * rdna_recurrent.QKV_ROW_ELEMS ..][0..rdna_recurrent.QKV_ROW_ELEMS]) |*x| {
                x.* = (r.float(f32) - 0.5) * 0.5;
            }
            for (0..rdna_recurrent.V_HEADS) |hv| {
                ba[t * rdna_recurrent.BA_ROW_ELEMS + hv] = (r.float(f32) - 0.5) * 3.0;
                ba[t * rdna_recurrent.BA_ROW_ELEMS + rdna_recurrent.V_HEADS + hv] =
                    if (hv == 3 and t == 0) 25.0 else (r.float(f32) - 0.5) * 2.0;
            }
        }
        for (0..rdna_recurrent.V_HEADS) |hv| {
            dt_bias[hv] = (r.float(f32) - 0.5) * 1.5;
            ssm_a[hv] = -0.05 - r.float(f32) * 0.15;
        }
        for (state_in) |*x| x.* = (r.float(f32) - 0.5) * 0.1;

        const want_qkv = try allocator.dupe(f32, qkv_in);
        defer allocator.free(want_qkv);
        const want_state = try allocator.dupe(f32, state_in);
        defer allocator.free(want_state);

        rdna_recurrent.pfGdnScanRef(want_qkv, ba, want_state, &dt_bias, &ssm_a, n_tok, cfg.oracle) catch {
            return ParityError.InvalidDispatchGeometry;
        };

        hashU32Le(inputs_hasher, n_tok);
        inputs_hasher.update(std.mem.sliceAsBytes(ba));
        inputs_hasher.update(std.mem.sliceAsBytes(&dt_bias));
        outputs_hasher.update(std.mem.sliceAsBytes(want_qkv));
        outputs_hasher.update(std.mem.sliceAsBytes(want_state));

        try dispatchAndComparePfGdnScan(sess, good_kernel, n_tok, qkv_in, ba, state_in, &dt_bias, &ssm_a, want_qkv, want_state);
        if (!wrong_rejected) {
            if (dispatchAndComparePfGdnScan(sess, wrong_kernel, n_tok, qkv_in, ba, state_in, &dt_bias, &ssm_a, want_qkv, want_state)) |_| {} else |err| switch (err) {
                ParityError.ParityMismatch => wrong_rejected = true,
                else => return err,
            }
        }
    }
    if (!wrong_rejected) return ParityError.PlantedWrongKernelPassed;
    return n_tok_cases.len;
}

/// Core end-to-end parity runner (used both by `main` with live ROCr HSA and by headless unit
/// tests with `hsa.MockState`).
pub fn runParity(allocator: std.mem.Allocator, rt: hsa.HsaRuntime, cfg: RunConfig) ParityError!AuditReport {
    var sess = try hsa.HsaSession.init(rt, cfg.chip);
    defer sess.deinit();

    // Verify BOTH HSACOs' SHA-256 hashes BEFORE loading either into ROCr.
    const good_co = try sess.loadCodeObjectVerified(cfg.hsaco_bytes, cfg.expected_hsaco_sha256);
    defer sess.unloadCodeObject(good_co);
    const good_k = try sess.lookupKernel(good_co, cfg.kernel.entryName());

    const wrong_co = try sess.loadCodeObjectVerified(cfg.wrong_hsaco_bytes, cfg.expected_wrong_hsaco_sha256);
    defer sess.unloadCodeObject(wrong_co);
    const wrong_k = try sess.lookupKernel(wrong_co, cfg.kernel.entryName());

    var in_hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var out_hasher = std.crypto.hash.sha2.Sha256.init(.{});

    const cases_run = switch (cfg.kernel) {
        .k_qsa_samp_topk => try runTopkParity(allocator, &sess, cfg, good_k, wrong_k, &in_hasher, &out_hasher),
        .k_qsa_topk => try runQsaTopkParity(allocator, &sess, cfg, good_k, wrong_k, &in_hasher, &out_hasher),
        .k_qsa_score => try runQsaScoreParity(allocator, &sess, cfg, good_k, wrong_k, &in_hasher, &out_hasher),
        .k_qsa_attn => try runQsaAttnParity(allocator, &sess, cfg, good_k, wrong_k, &in_hasher, &out_hasher),
        .k_qsa_combine => try runQsaCombineParity(allocator, &sess, cfg, good_k, wrong_k, &in_hasher, &out_hasher),
        .k_qsa_attn_pf => try runQsaAttnPfParity(allocator, &sess, cfg, good_k, wrong_k, &in_hasher, &out_hasher),
        .pf_gdn_scan => try runPfGdnScanParity(allocator, &sess, cfg, good_k, wrong_k, &in_hasher, &out_hasher),
        .qs_fmt_quant_q8_1_f32 => try runQ8Parity(allocator, &sess, cfg, good_k, wrong_k, &in_hasher, &out_hasher),
    };

    var in_digest: [32]u8 = undefined;
    var out_digest: [32]u8 = undefined;
    in_hasher.final(&in_digest);
    out_hasher.final(&out_digest);

    return .{
        .kernel = cfg.kernel,
        .cases_run = cases_run,
        .hsaco_sha256 = good_co.sha256_hex,
        .wrong_hsaco_sha256 = wrong_co.sha256_hex,
        .inputs_sha256 = std.fmt.bytesToHex(in_digest, .lower),
        .expected_outputs_sha256 = std.fmt.bytesToHex(out_digest, .lower),
        .script_sha256 = hsa.computeSha256Hex(cfg.script_bytes),
        .wrong_kernel_rejected = true,
    };
}

pub fn formatAuditLog(
    allocator: std.mem.Allocator,
    chip: []const u8,
    cmd_args: []const []const u8,
    report: AuditReport,
) ![]u8 {
    var cmd_buf: std.ArrayList(u8) = .empty;
    defer cmd_buf.deinit(allocator);
    for (cmd_args, 0..) |arg, i| {
        if (i > 0) try cmd_buf.append(allocator, ' ');
        try cmd_buf.appendSlice(allocator, arg);
    }
    return std.fmt.allocPrint(
        allocator,
        "[rdna-hsa-parity] status=PASS kernel={s} reference={s} chip={s} cases={d} wrong_kernel_rejected={}\n" ++
            "[rdna-hsa-parity] cmd={s}\n" ++
            "[rdna-hsa-parity] hsaco_sha256={s}\n" ++
            "[rdna-hsa-parity] wrong_hsaco_sha256={s}\n" ++
            "[rdna-hsa-parity] inputs_sha256={s}\n" ++
            "[rdna-hsa-parity] expected_outputs_sha256={s}\n" ++
            "[rdna-hsa-parity] script_sha256={s}\n",
        .{
            report.kernel.entryName(),
            report.kernel.referenceName(),
            chip,
            report.cases_run,
            report.wrong_kernel_rejected,
            cmd_buf.items,
            report.hsaco_sha256,
            report.wrong_hsaco_sha256,
            report.inputs_sha256,
            report.expected_outputs_sha256,
            report.script_sha256,
        },
    );
}

fn usage() noreturn {
    std.debug.print(
        "usage: qs-rdna-hsa-parity \\\n" ++
            "  --kernel <k_qsa_samp_topk|k_qsa_topk|k_qsa_score|k_qsa_attn|k_qsa_combine|k_qsa_attn_pf|pf_gdn_scan|qs_fmt_quant_q8_1_f32> \\\n" ++
            "  --chip <gfx1151> \\\n" ++
            "  --hsaco-fd <fd>=3 --expected-hsaco-sha256 <64-hex> \\\n" ++
            "  --planted-wrong-fd <fd>=3 --expected-wrong-hsaco-sha256 <64-hex> \\\n" ++
            "  --script-fd <fd>=3 [--hsa-lib <abs-path>] [--seed <u64>] \\\n" ++
            "  [--qst1-{{exp,rcp,rsq,log}}-fd <fd>=3 --expected-qst1-{{exp,rcp,rsq,log}}-sha256 <64-hex>]\n",
        .{},
    );
    std.process.exit(2);
}

fn parseInputFd(s: []const u8) fsopen.Fd {
    const v = std.fmt.parseInt(i32, s, 10) catch usage();
    if (v < 3) usage();
    return v;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    var kernel_opt: ?KernelChoice = null;
    var chip_opt: ?[]const u8 = null;
    var hsaco_fd_opt: ?fsopen.Fd = null;
    var expected_sha_opt: ?[]const u8 = null;
    var wrong_fd_opt: ?fsopen.Fd = null;
    var expected_wrong_sha_opt: ?[]const u8 = null;
    var script_fd_opt: ?fsopen.Fd = null;
    var hsa_lib_opt: ?[]const u8 = null;
    var seed_opt: ?u64 = null;
    var qst1_fds: [4]?fsopen.Fd = .{ null, null, null, null };
    var qst1_shas: [4]?[]const u8 = .{ null, null, null, null };

    var i: usize = 1;
    while (i < args.len) : (i += 2) {
        if (i + 1 >= args.len) usage();
        const k = args[i];
        const v = args[i + 1];
        if (std.mem.eql(u8, k, "--kernel")) {
            if (kernel_opt != null) usage();
            kernel_opt = KernelChoice.parse(v) orelse usage();
        } else if (std.mem.eql(u8, k, "--chip")) {
            if (chip_opt != null) usage();
            chip_opt = v;
        } else if (std.mem.eql(u8, k, "--hsaco-fd")) {
            if (hsaco_fd_opt != null) usage();
            hsaco_fd_opt = parseInputFd(v);
        } else if (std.mem.eql(u8, k, "--expected-hsaco-sha256")) {
            if (expected_sha_opt != null) usage();
            expected_sha_opt = v;
        } else if (std.mem.eql(u8, k, "--planted-wrong-fd")) {
            if (wrong_fd_opt != null) usage();
            wrong_fd_opt = parseInputFd(v);
        } else if (std.mem.eql(u8, k, "--expected-wrong-hsaco-sha256")) {
            if (expected_wrong_sha_opt != null) usage();
            expected_wrong_sha_opt = v;
        } else if (std.mem.eql(u8, k, "--script-fd")) {
            if (script_fd_opt != null) usage();
            script_fd_opt = parseInputFd(v);
        } else if (std.mem.eql(u8, k, "--hsa-lib")) {
            if (hsa_lib_opt != null) usage();
            hsa_lib_opt = v;
        } else if (std.mem.eql(u8, k, "--seed")) {
            if (seed_opt != null) usage();
            seed_opt = std.fmt.parseInt(u64, v, 0) catch usage();
        } else if (std.mem.eql(u8, k, "--qst1-rcp-fd")) {
            qst1_fds[0] = parseInputFd(v);
        } else if (std.mem.eql(u8, k, "--expected-qst1-rcp-sha256")) {
            qst1_shas[0] = v;
        } else if (std.mem.eql(u8, k, "--qst1-rsq-fd")) {
            qst1_fds[1] = parseInputFd(v);
        } else if (std.mem.eql(u8, k, "--expected-qst1-rsq-sha256")) {
            qst1_shas[1] = v;
        } else if (std.mem.eql(u8, k, "--qst1-exp-fd")) {
            qst1_fds[2] = parseInputFd(v);
        } else if (std.mem.eql(u8, k, "--expected-qst1-exp-sha256")) {
            qst1_shas[2] = v;
        } else if (std.mem.eql(u8, k, "--qst1-log-fd")) {
            qst1_fds[3] = parseInputFd(v);
        } else if (std.mem.eql(u8, k, "--expected-qst1-log-sha256")) {
            qst1_shas[3] = v;
        } else {
            usage();
        }
    }
    const seed: u64 = seed_opt orelse DEFAULT_SEED;

    const kernel = kernel_opt orelse usage();
    const chip = chip_opt orelse usage();
    const hsaco_fd = hsaco_fd_opt orelse usage();
    const expected_sha = expected_sha_opt orelse usage();
    const wrong_fd = wrong_fd_opt orelse usage();
    const expected_wrong_sha = expected_wrong_sha_opt orelse usage();
    const script_fd = script_fd_opt orelse usage();

    const hsaco_bytes = fsopen.readFdAlloc(allocator, hsaco_fd, MAX_HSACO_BYTES) catch |err| {
        std.debug.print("[rdna-hsa-parity] status=FAILED error={s} fd={d}\n", .{ @errorName(err), hsaco_fd });
        std.process.exit(1);
    };
    defer allocator.free(hsaco_bytes);

    const wrong_bytes = fsopen.readFdAlloc(allocator, wrong_fd, MAX_HSACO_BYTES) catch |err| {
        std.debug.print("[rdna-hsa-parity] status=FAILED error={s} fd={d}\n", .{ @errorName(err), wrong_fd });
        std.process.exit(1);
    };
    defer allocator.free(wrong_bytes);

    const script_bytes = fsopen.readFdAlloc(allocator, script_fd, MAX_SCRIPT_BYTES) catch |err| {
        std.debug.print("[rdna-hsa-parity] status=FAILED error={s} fd={d}\n", .{ @errorName(err), script_fd });
        std.process.exit(1);
    };
    defer allocator.free(script_bytes);

    var lib_path_z_buf: [1024]u8 = undefined;
    const explicit_lib_z: ?[:0]const u8 = if (hsa_lib_opt) |lp|
        std.fmt.bufPrintSentinel(&lib_path_z_buf, "{s}", .{lp}, 0) catch usage()
    else
        null;

    var qst1_tables: [4]?tt.TranscendentalTable = .{ null, null, null, null };
    defer for (&qst1_tables) |*tbl| {
        if (tbl.*) |*t| t.deinit(allocator);
    };
    for (0..4) |ti| {
        if (qst1_fds[ti] != null or qst1_shas[ti] != null) {
            const fd = qst1_fds[ti] orelse usage();
            const sha = qst1_shas[ti] orelse usage();
            const raw = fsopen.readFdAlloc(allocator, fd, MAX_QST1_BYTES) catch |err| {
                std.debug.print("[rdna-hsa-parity] status=FAILED qst1_read_error={s}\n", .{@errorName(err)});
                std.process.exit(1);
            };
            defer allocator.free(raw);
            qst1_tables[ti] = tt.TranscendentalTable.deserializeVerified(allocator, raw, sha) catch |err| {
                std.debug.print("[rdna-hsa-parity] status=FAILED qst1_verify_error={s}\n", .{@errorName(err)});
                std.process.exit(1);
            };
        }
    }
    const oracle: tt.UnaryOracle = .{
        .rcp = if (qst1_tables[0]) |*t| t else null,
        .rsq = if (qst1_tables[1]) |*t| t else null,
        .exp = if (qst1_tables[2]) |*t| t else null,
        .log = if (qst1_tables[3]) |*t| t else null,
    };

    const opened = openLiveHsaRuntime(explicit_lib_z) catch |err| {
        std.debug.print("[rdna-hsa-parity] status=UNVERIFIED error={s} (direct ROCr libhsa-runtime64.so unavailable; never treated as pass)\n", .{@errorName(err)});
        std.process.exit(3);
    };
    defer opened.close();

    const report = runParity(allocator, opened.rt, .{
        .kernel = kernel,
        .chip = chip,
        .hsaco_bytes = hsaco_bytes,
        .expected_hsaco_sha256 = expected_sha,
        .wrong_hsaco_bytes = wrong_bytes,
        .expected_wrong_hsaco_sha256 = expected_wrong_sha,
        .script_bytes = script_bytes,
        .seed = seed,
        .oracle = oracle,
    }) catch |err| {
        std.debug.print("[rdna-hsa-parity] status=FAILED kernel={s} chip={s} error={s}\n", .{ kernel.entryName(), chip, @errorName(err) });
        std.process.exit(1);
    };

    const log_text = try formatAuditLog(allocator, chip, args, report);
    defer allocator.free(log_text);
    try std.Io.File.stdout().writeStreamingAll(init.io, log_text);
}

// ============================================================================
// Headless Unit Tests (Mock ROCr HSA — macOS & Linux CI)
// ============================================================================

const MockGpuBehavior = struct {
    allocator: std.mem.Allocator,
    good_behavior: enum { exact, flip_zero_sign, flip_idx_bit, clobber_canary, corrupt_q8_byte } = .exact,
    wrong_behavior: enum { wrong_output, secretly_exact } = .wrong_output,
};

fn mockTopkHandler(ctx: ?*anyopaque, code_id: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const beh: *const MockGpuBehavior = @ptrCast(@alignCast(ctx.?));
    const ka: *const rdna_sampling.QsaSampTopkKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const req = rdna_sampling.requiredLogitsElems(ka.vocab_size, ka.batch_size);
    const logits: [*]const f32 = @ptrFromInt(ka.logits_ptr);
    const out_base: [*]u8 = @ptrFromInt(ka.out_buf_ptr);

    const out_slots = @as(usize, ka.batch_size) * rdna_sampling.TOPK;
    const tmp_idx = beh.allocator.alloc(u32, out_slots) catch @panic("OOM");
    defer beh.allocator.free(tmp_idx);
    const tmp_val = beh.allocator.alloc(f32, out_slots) catch @panic("OOM");
    defer beh.allocator.free(tmp_val);
    @memset(tmp_idx, CANARY_IDX);
    for (tmp_val) |*v| v.* = @bitCast(CANARY_VAL_BITS);

    const written = rdna_sampling.qsaSampTopkRef(
        beh.allocator,
        logits[0..req],
        ka.vocab_size,
        ka.batch_size,
        tmp_idx,
        tmp_val,
    ) catch @panic("ref failed");

    const is_wrong = (code_id == 2);
    for (0..ka.batch_size) |b| {
        const rb = b * rdna_sampling.ROW_OUT_BYTES;
        const dst_idx: [*]align(1) u32 = @ptrCast(out_base + rb);
        const dst_val: [*]align(1) u32 = @ptrCast(out_base + rb + 2048);
        for (0..written) |s| {
            dst_idx[s] = tmp_idx[b * rdna_sampling.TOPK + s];
            dst_val[s] = @bitCast(tmp_val[b * rdna_sampling.TOPK + s]);
        }
        if (is_wrong and beh.wrong_behavior == .wrong_output) {
            dst_idx[0] ^= 1;
        } else if (!is_wrong) {
            switch (beh.good_behavior) {
                .exact => {},
                .flip_zero_sign => dst_val[0] ^= 0x8000_0000,
                .flip_idx_bit => dst_idx[0] ^= 1,
                .clobber_canary => if (written < rdna_sampling.TOPK) {
                    dst_idx[written] = 0;
                },
                .corrupt_q8_byte => {},
            }
        }
    }
}

fn mockQsaTopkHandler(ctx: ?*anyopaque, code_id: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const beh: *const MockGpuBehavior = @ptrCast(@alignCast(ctx.?));
    const ka: *const rdna_attn.QsaTopkKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const scores_len = @as(usize, ka.nrows) * @as(usize, ka.stride);
    const sel_len = @as(usize, ka.nrows) * rdna_attn.ROW_SEL_STRIDE_U32;
    const scores: [*]const f32 = @ptrFromInt(ka.scores_ptr);
    const dst_sel: [*]u32 = @ptrFromInt(ka.sel_ptr);

    rdna_attn.qsaTopkRef(
        scores[0..scores_len],
        dst_sel[0..sel_len],
        ka.pos0,
        ka.nrows,
        ka.stride,
        ka.ncols,
    ) catch @panic("qsaTopkRef failed");

    const is_wrong = (code_id == 2);
    if (is_wrong and beh.wrong_behavior == .wrong_output) {
        dst_sel[0] ^= 1;
    } else if (!is_wrong) {
        switch (beh.good_behavior) {
            .exact => {},
            .flip_zero_sign => dst_sel[3] ^= 1, // 1-bit flip in header threshold / mode word
            .flip_idx_bit => if (dst_sel[2] != 0) {
                dst_sel[4] ^= 1;
            },
            .clobber_canary => if (dst_sel[2] == 0) {
                dst_sel[4] = 0; // clobber untouched Mode 0 tail canary
            },
            .corrupt_q8_byte => {},
        }
    }
}

fn mockQsaScoreHandler(ctx: ?*anyopaque, code_id: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const beh: *const MockGpuBehavior = @ptrCast(@alignCast(ctx.?));
    const ka: *const rdna_attn.QsaScoreKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const iq_len = @as(usize, ka.nrows) * rdna_attn.SCORE_Q_ROW_ELEMS;
    const ip_len = @as(usize, ka.nv_max) * rdna_attn.SCORE_HEAD_DIM;
    const scores_len = @as(usize, ka.nrows) * @as(usize, ka.stride);
    const iq: [*]const f32 = @ptrFromInt(ka.iq_ptr);
    const ip: [*]const f16 = @ptrFromInt(ka.ip_ptr);
    const dst: [*]f32 = @ptrFromInt(ka.scores_ptr);

    rdna_attn.qsaScoreRef(
        iq[0..iq_len],
        ip[0..ip_len],
        dst[0..scores_len],
        ka.pos0,
        ka.nrows,
        ka.stride,
        ka.nv_max,
    ) catch @panic("qsaScoreRef failed");

    const dst_u32: [*]u32 = @ptrCast(dst);
    const is_wrong = (code_id == 2);
    if (is_wrong and beh.wrong_behavior == .wrong_output) {
        dst_u32[0] ^= 1;
    } else if (!is_wrong) {
        switch (beh.good_behavior) {
            .exact => {},
            .flip_zero_sign => dst_u32[0] ^= 0x8000_0000,
            .flip_idx_bit => dst_u32[0] ^= 1,
            .clobber_canary => if (ka.stride > ka.nv_max) {
                dst_u32[ka.nv_max] = 0;
            },
            .corrupt_q8_byte => {},
        }
    }
}

fn mockQ8Handler(ctx: ?*anyopaque, code_id: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const beh: *const MockGpuBehavior = @ptrCast(@alignCast(ctx.?));
    const ka: *const Q8_1F32QuantKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const src: [*]const f32 = @ptrFromInt(ka.src_ptr);
    const out_len = (@as(usize, ka.num_elems) / 32) * 40;
    const dst: [*]u8 = @ptrFromInt(ka.out_ptr);
    _ = qf.quantizeRow(.q8_1_f32, src[0..ka.num_elems], dst[0..out_len]) catch @panic("quant ref failed");

    const is_wrong = (code_id == 2);
    if (is_wrong and beh.wrong_behavior == .wrong_output) {
        // Flip a scale/sum byte on non-zero blocks (or byte 0 if zero).
        dst[out_len - 1] ^= 0x01;
    } else if (!is_wrong and beh.good_behavior == .corrupt_q8_byte) {
        dst[out_len - 1] ^= 0x01;
    }
}

test "rdna_hsa_parity: k_qsa_samp_topk green path, 4-hash audit log, 1-bit mismatch failures, and planted wrong-kernel enforcement" {
    const a = std.testing.allocator;
    const good_co = "good-topk-hsaco";
    const wrong_co = "wrong-topk-hsaco";
    const script_src = "#!/usr/bin/env bash\necho parity\n";
    const good_sha = hsa.computeSha256Hex(good_co);
    const wrong_sha = hsa.computeSha256Hex(wrong_co);

    // 1. Green path: exact match + planted wrong kernel rejected + all 4 hashes logged.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .wrong_output };
        mock.handler = mockTopkHandler;
        mock.handler_ctx = &beh;

        const rep = try runParity(a, mock.runtime(), .{
            .kernel = .k_qsa_samp_topk,
            .chip = "gfx1151",
            .hsaco_bytes = good_co,
            .expected_hsaco_sha256 = &good_sha,
            .wrong_hsaco_bytes = wrong_co,
            .expected_wrong_hsaco_sha256 = &wrong_sha,
            .script_bytes = script_src,
            .compact_cases = true,
        });
        try std.testing.expectEqual(@as(usize, 4), rep.cases_run);
        try std.testing.expect(rep.wrong_kernel_rejected);
        try std.testing.expectEqualStrings(&good_sha, &rep.hsaco_sha256);
        try std.testing.expectEqualStrings(&wrong_sha, &rep.wrong_hsaco_sha256);
        try std.testing.expectEqualStrings(&hsa.computeSha256Hex(script_src), &rep.script_sha256);

        const log = try formatAuditLog(a, "gfx1151", &.{ "qs-rdna-hsa-parity", "--kernel", "k_qsa_samp_topk" }, rep);
        defer a.free(log);
        try std.testing.expect(std.mem.indexOf(u8, log, "status=PASS") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "reference=quickgroup_rdna_sampling.qsaSampTopkRef") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "hsaco_sha256=") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "inputs_sha256=") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "expected_outputs_sha256=") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "script_sha256=") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "wrong_kernel_rejected=true") != null);
    }

    // 2. Red paths: 1-bit sign flip (+0/-0), 1-bit index flip, and clobbered V<512 canary MUST fail ParityMismatch.
    for ([_]@TypeOf(@as(MockGpuBehavior, undefined).good_behavior){ .flip_zero_sign, .flip_idx_bit, .clobber_canary }) |bad_mode| {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = bad_mode, .wrong_behavior = .wrong_output };
        mock.handler = mockTopkHandler;
        mock.handler_ctx = &beh;

        try std.testing.expectError(
            ParityError.ParityMismatch,
            runParity(a, mock.runtime(), .{
                .kernel = .k_qsa_samp_topk,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            }),
        );
    }

    // 3. Red path: planted wrong kernel that passes comparison MUST fail PlantedWrongKernelPassed.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .secretly_exact };
        mock.handler = mockTopkHandler;
        mock.handler_ctx = &beh;

        try std.testing.expectError(
            ParityError.PlantedWrongKernelPassed,
            runParity(a, mock.runtime(), .{
                .kernel = .k_qsa_samp_topk,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            }),
        );
    }
}

test "rdna_hsa_parity: qs_fmt_quant_q8_1_f32 green path, 1-byte mismatch failure, planted wrong kernel, and missing ROCr fails closed" {
    const a = std.testing.allocator;
    const good_co = "good-q8-hsaco";
    const wrong_co = "wrong-q8-hsaco";
    const script_src = "#!/usr/bin/env bash\necho q8\n";
    const good_sha = hsa.computeSha256Hex(good_co);
    const wrong_sha = hsa.computeSha256Hex(wrong_co);

    // 1. Green path
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 256;
        mock.kernarg_segment_size = 20;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .wrong_output };
        mock.handler = mockQ8Handler;
        mock.handler_ctx = &beh;

        const rep = try runParity(a, mock.runtime(), .{
            .kernel = .qs_fmt_quant_q8_1_f32,
            .chip = "gfx1151",
            .hsaco_bytes = good_co,
            .expected_hsaco_sha256 = &good_sha,
            .wrong_hsaco_bytes = wrong_co,
            .expected_wrong_hsaco_sha256 = &wrong_sha,
            .script_bytes = script_src,
            .compact_cases = true,
        });
        try std.testing.expectEqual(@as(usize, 3), rep.cases_run);
        try std.testing.expect(rep.wrong_kernel_rejected);
    }

    // 2. 1-byte mismatch fails closed.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 256;
        mock.kernarg_segment_size = 20;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .corrupt_q8_byte, .wrong_behavior = .wrong_output };
        mock.handler = mockQ8Handler;
        mock.handler_ctx = &beh;

        try std.testing.expectError(
            ParityError.ParityMismatch,
            runParity(a, mock.runtime(), .{
                .kernel = .qs_fmt_quant_q8_1_f32,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            }),
        );
    }

    // 3. Planted wrong kernel that passes fails closed.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 256;
        mock.kernarg_segment_size = 20;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .secretly_exact };
        mock.handler = mockQ8Handler;
        mock.handler_ctx = &beh;

        try std.testing.expectError(
            ParityError.PlantedWrongKernelPassed,
            runParity(a, mock.runtime(), .{
                .kernel = .qs_fmt_quant_q8_1_f32,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            }),
        );
    }

    // 4. Absent ROCr library fails closed with HsaRuntimeUnavailable (never skips).
    try std.testing.expectError(
        hsa.HsaError.HsaRuntimeUnavailable,
        openLiveHsaRuntime("/nonexistent/libhsa-runtime64.so.1"),
    );
}

test "rdna_hsa_parity: k_qsa_topk green path (modes 0/1/2 + ties + signed zero), 5-hash audit log, 1-bit red paths, and planted wrong-kernel enforcement" {
    const a = std.testing.allocator;
    const good_co = "good-qsa-topk-hsaco";
    const wrong_co = "wrong-qsa-topk-hsaco";
    const script_src = "#!/usr/bin/env bash\necho qsa-topk\n";
    const good_sha = hsa.computeSha256Hex(good_co);
    const wrong_sha = hsa.computeSha256Hex(wrong_co);

    // 1. Green path across Mode 0 (nv<=512), Mode 1 (nv>512 && ncols<=1024), Mode 2 (ncols>1024) + ties + +/-0.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 17920;
        mock.kernarg_segment_size = 32;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .wrong_output };
        mock.handler = mockQsaTopkHandler;
        mock.handler_ctx = &beh;

        const rep = try runParity(a, mock.runtime(), .{
            .kernel = .k_qsa_topk,
            .chip = "gfx1151",
            .hsaco_bytes = good_co,
            .expected_hsaco_sha256 = &good_sha,
            .wrong_hsaco_bytes = wrong_co,
            .expected_wrong_hsaco_sha256 = &wrong_sha,
            .script_bytes = script_src,
            .compact_cases = true,
        });
        try std.testing.expectEqual(@as(usize, 3), rep.cases_run);
        try std.testing.expect(rep.wrong_kernel_rejected);
        try std.testing.expectEqualStrings(&good_sha, &rep.hsaco_sha256);
        try std.testing.expectEqualStrings(&wrong_sha, &rep.wrong_hsaco_sha256);

        const log = try formatAuditLog(a, "gfx1151", &.{ "qs-rdna-hsa-parity", "--kernel", "k_qsa_topk" }, rep);
        defer a.free(log);
        try std.testing.expect(std.mem.indexOf(u8, log, "status=PASS") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "reference=quickgroup_rdna_attn.qsaTopkRef") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "wrong_kernel_rejected=true") != null);
    }

    // 2. Red paths: 1-bit header flip, 1-bit selected-index flip, and clobbered Mode 0 tail canary MUST fail.
    for ([_]@TypeOf(@as(MockGpuBehavior, undefined).good_behavior){ .flip_zero_sign, .flip_idx_bit, .clobber_canary }) |bad_mode| {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 17920;
        mock.kernarg_segment_size = 32;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = bad_mode, .wrong_behavior = .wrong_output };
        mock.handler = mockQsaTopkHandler;
        mock.handler_ctx = &beh;

        try std.testing.expectError(
            ParityError.ParityMismatch,
            runParity(a, mock.runtime(), .{
                .kernel = .k_qsa_topk,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            }),
        );
    }

    // 3. Red path: planted wrong kernel that matches MUST fail PlantedWrongKernelPassed.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 17920;
        mock.kernarg_segment_size = 32;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .secretly_exact };
        mock.handler = mockQsaTopkHandler;
        mock.handler_ctx = &beh;

        try std.testing.expectError(
            ParityError.PlantedWrongKernelPassed,
            runParity(a, mock.runtime(), .{
                .kernel = .k_qsa_topk,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            }),
        );
    }
}

test "rdna_hsa_parity: k_qsa_score green path, 5-hash audit log, 1-bit red paths, and planted wrong-kernel enforcement" {
    const a = std.testing.allocator;
    const good_co = "good-qsa-score-hsaco";
    const wrong_co = "wrong-qsa-score-hsaco";
    const script_src = "#!/usr/bin/env bash\necho qsa-score\n";
    const good_sha = hsa.computeSha256Hex(good_co);
    const wrong_sha = hsa.computeSha256Hex(wrong_co);

    // 1. Green path across masked/edges, tie+subnormal, and random multi-row grids.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 0;
        mock.kernarg_segment_size = 40;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .wrong_output };
        mock.handler = mockQsaScoreHandler;
        mock.handler_ctx = &beh;

        const rep = try runParity(a, mock.runtime(), .{
            .kernel = .k_qsa_score,
            .chip = "gfx1151",
            .hsaco_bytes = good_co,
            .expected_hsaco_sha256 = &good_sha,
            .wrong_hsaco_bytes = wrong_co,
            .expected_wrong_hsaco_sha256 = &wrong_sha,
            .script_bytes = script_src,
            .compact_cases = true,
        });
        try std.testing.expectEqual(@as(usize, 3), rep.cases_run);
        try std.testing.expect(rep.wrong_kernel_rejected);
        try std.testing.expectEqualStrings(&good_sha, &rep.hsaco_sha256);
        try std.testing.expectEqualStrings(&wrong_sha, &rep.wrong_hsaco_sha256);

        const log = try formatAuditLog(a, "gfx1151", &.{ "qs-rdna-hsa-parity", "--kernel", "k_qsa_score" }, rep);
        defer a.free(log);
        try std.testing.expect(std.mem.indexOf(u8, log, "status=PASS") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "reference=quickgroup_rdna_attn.qsaScoreRef") != null);
        try std.testing.expect(std.mem.indexOf(u8, log, "wrong_kernel_rejected=true") != null);
    }

    // 2. Red paths: 1-bit sign flip, 1-bit LSB flip, and clobbered tail canary MUST fail.
    for ([_]@TypeOf(@as(MockGpuBehavior, undefined).good_behavior){ .flip_zero_sign, .flip_idx_bit, .clobber_canary }) |bad_mode| {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 0;
        mock.kernarg_segment_size = 40;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = bad_mode, .wrong_behavior = .wrong_output };
        mock.handler = mockQsaScoreHandler;
        mock.handler_ctx = &beh;

        try std.testing.expectError(
            ParityError.ParityMismatch,
            runParity(a, mock.runtime(), .{
                .kernel = .k_qsa_score,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            }),
        );
    }

    // 3. Red path: planted wrong kernel that matches MUST fail PlantedWrongKernelPassed.
    {
        var mock = hsa.MockState.init(a);
        defer mock.deinit();
        mock.group_segment_size = 0;
        mock.kernarg_segment_size = 40;
        var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .secretly_exact };
        mock.handler = mockQsaScoreHandler;
        mock.handler_ctx = &beh;

        try std.testing.expectError(
            ParityError.PlantedWrongKernelPassed,
            runParity(a, mock.runtime(), .{
                .kernel = .k_qsa_score,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            }),
        );
    }
}

test "rdna_hsa_parity: every q8_1_f32 case (full and compact) stays finite and inside agreed single-owner amax range" {
    const a = std.testing.allocator;
    const min_agreed_amax: f32 = qf.codecs.gguf_codecs.Q8_1_F32_MIN_NORMAL_AMAX;
    const max_agreed_amax: f32 = qf.codecs.gguf_codecs.Q8_1_F32_MAX_FINITE_SUM_AMAX;

    for ([_][]const Q8CaseSpec{ &Q8_FULL_CASES, &Q8_COMPACT_CASES }) |case_list| {
        var prng = std.Random.DefaultPrng.init(DEFAULT_SEED);
        for (case_list) |spec| {
            try std.testing.expectEqual(@as(u32, 0), spec.num_elems % 32);
            const src = try buildQ8CaseInput(a, spec, &prng);
            defer a.free(src);

            var off: usize = 0;
            while (off < src.len) : (off += 32) {
                var amax: f32 = 0.0;
                for (src[off .. off + 32]) |x| {
                    try std.testing.expect(std.math.isFinite(x));
                    const ax = @abs(x);
                    if (ax > amax) amax = ax;
                }
                if (amax != 0.0) {
                    try std.testing.expect(amax >= min_agreed_amax);
                    try std.testing.expect(amax <= max_agreed_amax);
                }
            }
        }
    }
}

fn mockQsaAttnHandler(ctx: ?*anyopaque, code_id: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const beh: *const MockGpuBehavior = @ptrCast(@alignCast(ctx.?));
    const ka: *const rdna_attn.QsaAttnKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const nrows: usize = @intCast(ka.nrows);
    const kv_slots: usize = @intCast(ka.pos0 + ka.nrows);
    const q: [*]const f32 = @ptrFromInt(ka.q_ptr);
    const k: [*]const f32 = @ptrFromInt(ka.k_cache_ptr);
    const v: [*]const f32 = @ptrFromInt(ka.v_cache_ptr);
    const sel: [*]const u32 = @ptrFromInt(ka.sel_ptr);
    const po: [*]f32 = @ptrFromInt(ka.part_o_ptr);
    const pml: [*]f32 = @ptrFromInt(ka.part_ml_ptr);
    const po_len = nrows * rdna_attn.ATTN_Q_HEADS * rdna_attn.ATTN_MAX_CHUNKS * rdna_attn.ATTN_HEAD_DIM;
    const pml_len = nrows * rdna_attn.ATTN_Q_HEADS * rdna_attn.ATTN_MAX_CHUNKS * 2;

    rdna_attn.qsaAttnRef(
        q[0 .. nrows * rdna_attn.ATTN_Q_ROW_ELEMS],
        k[0 .. kv_slots * rdna_attn.ATTN_KV_ROW_ELEMS],
        v[0 .. kv_slots * rdna_attn.ATTN_KV_ROW_ELEMS],
        sel[0 .. nrows * rdna_attn.ROW_SEL_STRIDE_U32],
        po[0..po_len],
        pml[0..pml_len],
        ka.pos0,
        ka.nrows,
        ka.scale,
        tt.UnaryOracle.IEEE_FALLBACK,
    ) catch @panic("qsaAttnRef failed");

    const po_u32: [*]u32 = @ptrCast(po);
    if ((code_id == 2 and beh.wrong_behavior == .wrong_output) or (code_id != 2 and beh.good_behavior == .flip_idx_bit)) {
        po_u32[0] ^= 1;
    }
}

fn mockQsaCombineHandler(ctx: ?*anyopaque, code_id: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const beh: *const MockGpuBehavior = @ptrCast(@alignCast(ctx.?));
    const ka: *const rdna_attn.QsaCombineKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const nrows: usize = @intCast(ka.nrows);
    const out: [*]f32 = @ptrFromInt(ka.out_ptr);
    const gate: [*]const f32 = @ptrFromInt(ka.gate_ptr);
    const po: [*]const f32 = @ptrFromInt(ka.part_o_ptr);
    const pml: [*]const f32 = @ptrFromInt(ka.part_ml_ptr);

    rdna_attn.qsaCombineRef(
        out[0 .. nrows * rdna_attn.ATTN_Q_ROW_ELEMS],
        gate[0 .. nrows * rdna_attn.ATTN_Q_ROW_ELEMS],
        po[0 .. nrows * rdna_attn.ATTN_Q_HEADS * rdna_attn.ATTN_MAX_CHUNKS * rdna_attn.ATTN_HEAD_DIM],
        pml[0 .. nrows * rdna_attn.ATTN_Q_HEADS * rdna_attn.ATTN_MAX_CHUNKS * 2],
        ka.pos0,
        ka.nrows,
        tt.UnaryOracle.IEEE_FALLBACK,
    ) catch @panic("qsaCombineRef failed");

    const out_u32: [*]u32 = @ptrCast(out);
    if ((code_id == 2 and beh.wrong_behavior == .wrong_output) or (code_id != 2 and beh.good_behavior == .flip_idx_bit)) {
        out_u32[0] ^= 1;
    }
}

fn mockQsaAttnPfHandler(ctx: ?*anyopaque, code_id: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const beh: *const MockGpuBehavior = @ptrCast(@alignCast(ctx.?));
    const ka: *const rdna_attn.QsaAttnPfKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const nrows: usize = @intCast(ka.nrows);
    const kv_slots: usize = @intCast(ka.pos0 + ka.nrows);
    const out: [*]f32 = @ptrFromInt(ka.out_ptr);
    const q: [*]const f32 = @ptrFromInt(ka.q_ptr);
    const k: [*]const f32 = @ptrFromInt(ka.k_cache_ptr);
    const v: [*]const f32 = @ptrFromInt(ka.v_cache_ptr);
    const gate: [*]const f32 = @ptrFromInt(ka.gate_ptr);
    const sel: [*]const u32 = @ptrFromInt(ka.sel_ptr);

    rdna_attn.qsaAttnPfRef(
        out[0 .. nrows * rdna_attn.ATTN_Q_ROW_ELEMS],
        q[0 .. nrows * rdna_attn.ATTN_Q_ROW_ELEMS],
        k[0 .. kv_slots * rdna_attn.ATTN_KV_ROW_ELEMS],
        v[0 .. kv_slots * rdna_attn.ATTN_KV_ROW_ELEMS],
        gate[0 .. nrows * rdna_attn.ATTN_Q_ROW_ELEMS],
        sel[0 .. nrows * rdna_attn.ROW_SEL_STRIDE_U32],
        ka.pos0,
        ka.nrows,
        ka.scale,
        tt.UnaryOracle.IEEE_FALLBACK,
    ) catch @panic("qsaAttnPfRef failed");

    const out_u32: [*]u32 = @ptrCast(out);
    if ((code_id == 2 and beh.wrong_behavior == .wrong_output) or (code_id != 2 and beh.good_behavior == .flip_idx_bit)) {
        out_u32[0] ^= 1;
    }
}

fn mockPfGdnScanHandler(ctx: ?*anyopaque, code_id: u64, pkt: *const hsa.KernelDispatchPacket) void {
    const beh: *const MockGpuBehavior = @ptrCast(@alignCast(ctx.?));
    const ka: *const rdna_recurrent.PfGdnScanKernarg = @ptrCast(@alignCast(pkt.kernarg_address.?));
    const padded = rdna_recurrent.requiredQkvRows(ka.n_tok);
    const qkv: [*]f32 = @ptrFromInt(ka.qkv_conv_ptr);
    const ba: [*]const f32 = @ptrFromInt(ka.ba_ptr);
    const state: [*]f32 = @ptrFromInt(ka.state_ptr);
    const dt_bias: [*]const f32 = @ptrFromInt(ka.dt_bias_ptr);
    const ssm_a: [*]const f32 = @ptrFromInt(ka.ssm_a_ptr);

    rdna_recurrent.pfGdnScanRef(
        qkv[0 .. padded * rdna_recurrent.QKV_ROW_ELEMS],
        ba[0 .. @as(usize, ka.n_tok) * rdna_recurrent.BA_ROW_ELEMS],
        state[0..rdna_recurrent.STATE_ELEMS],
        dt_bias[0..rdna_recurrent.V_HEADS],
        ssm_a[0..rdna_recurrent.V_HEADS],
        ka.n_tok,
        tt.UnaryOracle.IEEE_FALLBACK,
    ) catch @panic("pfGdnScanRef failed");

    const st_u32: [*]u32 = @ptrCast(state);
    if ((code_id == 2 and beh.wrong_behavior == .wrong_output) or (code_id != 2 and beh.good_behavior == .flip_idx_bit)) {
        st_u32[0] ^= 1;
    }
}

test "rdna_hsa_parity: k_qsa_attn, k_qsa_combine, k_qsa_attn_pf, and pf_gdn_scan green + 1-bit red + wrong-kernel enforcement" {
    const a = std.testing.allocator;
    const cases = [_]struct {
        kernel: KernelChoice,
        ka_bytes: u32,
        lds: u32,
        handler: *const fn (?*anyopaque, u64, *const hsa.KernelDispatchPacket) void,
    }{
        .{ .kernel = .k_qsa_attn, .ka_bytes = 64, .lds = 0, .handler = mockQsaAttnHandler },
        .{ .kernel = .k_qsa_combine, .ka_bytes = 40, .lds = 0, .handler = mockQsaCombineHandler },
        .{ .kernel = .k_qsa_attn_pf, .ka_bytes = 64, .lds = 0, .handler = mockQsaAttnPfHandler },
        .{ .kernel = .pf_gdn_scan, .ka_bytes = 72, .lds = rdna_recurrent.LDS_BYTES, .handler = mockPfGdnScanHandler },
    };

    for (cases) |tc| {
        const good_co = tc.kernel.entryName();
        const wrong_co = tc.kernel.referenceName();
        const script_src = "#!/usr/bin/env bash\necho attn-gdn\n";
        const good_sha = hsa.computeSha256Hex(good_co);
        const wrong_sha = hsa.computeSha256Hex(wrong_co);

        // 1. Green path
        {
            var mock = hsa.MockState.init(a);
            defer mock.deinit();
            mock.group_segment_size = tc.lds;
            mock.kernarg_segment_size = tc.ka_bytes;
            var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .wrong_output };
            mock.handler = tc.handler;
            mock.handler_ctx = &beh;

            const rep = try runParity(a, mock.runtime(), .{
                .kernel = tc.kernel,
                .chip = "gfx1151",
                .hsaco_bytes = good_co,
                .expected_hsaco_sha256 = &good_sha,
                .wrong_hsaco_bytes = wrong_co,
                .expected_wrong_hsaco_sha256 = &wrong_sha,
                .script_bytes = script_src,
                .compact_cases = true,
            });
            try std.testing.expectEqual(@as(usize, 2), rep.cases_run);
            try std.testing.expect(rep.wrong_kernel_rejected);
        }

        // 2. 1-bit flip red path
        {
            var mock = hsa.MockState.init(a);
            defer mock.deinit();
            mock.group_segment_size = tc.lds;
            mock.kernarg_segment_size = tc.ka_bytes;
            var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .flip_idx_bit, .wrong_behavior = .wrong_output };
            mock.handler = tc.handler;
            mock.handler_ctx = &beh;

            try std.testing.expectError(
                ParityError.ParityMismatch,
                runParity(a, mock.runtime(), .{
                    .kernel = tc.kernel,
                    .chip = "gfx1151",
                    .hsaco_bytes = good_co,
                    .expected_hsaco_sha256 = &good_sha,
                    .wrong_hsaco_bytes = wrong_co,
                    .expected_wrong_hsaco_sha256 = &wrong_sha,
                    .script_bytes = script_src,
                    .compact_cases = true,
                }),
            );
        }

        // 3. Planted wrong kernel that matches MUST fail PlantedWrongKernelPassed
        {
            var mock = hsa.MockState.init(a);
            defer mock.deinit();
            mock.group_segment_size = tc.lds;
            mock.kernarg_segment_size = tc.ka_bytes;
            var beh: MockGpuBehavior = .{ .allocator = a, .good_behavior = .exact, .wrong_behavior = .secretly_exact };
            mock.handler = tc.handler;
            mock.handler_ctx = &beh;

            try std.testing.expectError(
                ParityError.PlantedWrongKernelPassed,
                runParity(a, mock.runtime(), .{
                    .kernel = tc.kernel,
                    .chip = "gfx1151",
                    .hsaco_bytes = good_co,
                    .expected_hsaco_sha256 = &good_sha,
                    .wrong_hsaco_bytes = wrong_co,
                    .expected_wrong_hsaco_sha256 = &wrong_sha,
                    .script_bytes = script_src,
                    .compact_cases = true,
                }),
            );
        }
    }
}

test "rdna_hsa_parity: usage() compiles cleanly (escaped braces in format string)" {
    const u_fn: *const fn () noreturn = &usage;
    try std.testing.expect(@intFromPtr(u_fn) != 0);
}
