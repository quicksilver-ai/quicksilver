// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-rdna-recurrent` — Native AMD RDNA assembly recurrent / Gated DeltaNet kernels
//! (`pf_gdn_scan`, #207).
//!
//! Covers `gfx1151` (Strix Halo, RDNA 3.5) and `gfx1201` (RDNA 4, build-and-inspect only until
//! physical RDNA 4 hardware is available).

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

pub const PIN_PLASM_PR104: []const u8 = "03a86340fd07f29eeaeb0d4f21139b60143998b2";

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
}

pub const PF_GDN_SCAN_GFX1151_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1151/pf_gdn_scan.s");

pub const PF_GDN_SCAN_GFX1201_CONTRACT: hsaco.AsmKernelContract =
    hsaco.lookupAsmContractComptime(ASM_CONTRACTS_MANIFEST, "kernels/gfx1201/pf_gdn_scan.s");

comptime {
    for ([_]hsaco.AsmKernelContract{ PF_GDN_SCAN_GFX1151_CONTRACT, PF_GDN_SCAN_GFX1201_CONTRACT }) |c| {
        if (c.kernarg_bytes != @sizeOf(PfGdnScanKernarg)) {
            @compileError("asm_contracts.tsv kernarg_bytes disagrees with PfGdnScanKernarg");
        }
        if (c.lds_bytes != LDS_BYTES) {
            @compileError("asm_contracts.tsv lds_bytes disagrees with LDS_BYTES");
        }
        if (!c.fp_mode.isPreciseCompatible()) {
            @compileError("asm_contracts.tsv fp_mode is not precise-compatible");
        }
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

/// Single-owner exact CPU reference for `pf_gdn_scan` (`gfx1151` and `gfx1201`), matching every
/// FMA, wave-sum DPP order, transcendental sequence (`v_rsq_f32`, `v_exp_f32`, `v_rcp_f32`, `v_log_f32`),
/// and 4-way split accumulator reduction in `pf_gdn_scan.s`.
///
/// Mutates `state` (`[32][128][128]`) in-place and overwrites the V portion of `qkv_conv`
/// (`qkv_conv[t * 8192 + 4096 + hv * 128 + j]`) with pre-norm `o[t][hv][j]`.
pub fn pfGdnScanRef(
    qkv_conv: []f32,
    ba: []const f32,
    state: []f32,
    dt_bias: []const f32,
    ssm_a: []const f32,
    n_tok: u32,
    oracle: UnaryOracle,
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
        const hk = hv & (K_HEADS - 1);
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
    }) |rel| {
        try std.testing.expectEqual(
            common_header.backends_tsv.UnitMathMode.precise,
            try common_header.backends_tsv.lookupMathMode(BACKENDS_MANIFEST, rel),
        );
    }

    const blobs = [_]hsaco.ProvenanceBlob{
        .{ .local_path = "kernels/gfx1151/pf_gdn_scan.s", .bytes = PF_GDN_SCAN_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1201/pf_gdn_scan.s", .bytes = PF_GDN_SCAN_GFX1201_ASM },
    };
    const pins = [_]hsaco.ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_PR104 },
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
