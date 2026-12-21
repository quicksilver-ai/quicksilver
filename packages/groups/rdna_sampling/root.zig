// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-rdna-sampling` — Native AMD RDNA assembly sampling kernels (#207).
//!
//! Endpoint label note: `quickpack.yaml` declares `endpoints: [hip]` and `backends.tsv` declares
//! `hip\tprecise` because `quickdevice` currently maps `gfx1151` to `hip`. This is strictly a
//! package-matching label, not a runtime choice between HIP and direct HSA (which remains open
//! under #310). Note also that `src/backend/backend.zig` currently refuses prebuilt binaries
//! marked `.precise` at load time; lifting that gate for audited HSACOs belongs to #310.

const std = @import("std");
const common_header = @import("quickgroup_common_header");
const common = @import("quickgroup_common");

pub const hsaco = common.hsaco_validator;

pub const PACKAGE_MANIFEST: []const u8 = @embedFile("quickpack.yaml");
pub const BACKENDS_MANIFEST: []const u8 = @embedFile("backends.tsv");
pub const ASM_CONTRACTS_MANIFEST: []const u8 = @embedFile("asm_contracts.tsv");
pub const PROVENANCE_MANIFEST: []const u8 = @embedFile("PROVENANCE.tsv");
pub const NOTICE_TEXT: []const u8 = @embedFile("NOTICE");

pub const QSA_SAMP_TOPK_GFX1151_ASM: []const u8 = @embedFile("kernels/gfx1151/qsa_samp_topk.s");

pub const PIN_PLASM_PR104: []const u8 = "03a86340fd07f29eeaeb0d4f21139b60143998b2";

/// Number of top logits extracted per row by `k_qsa_samp_topk`.
pub const TOPK: usize = 512;

/// Output byte stride per row in `out_buf`: 512 x u32 indices (+0x000) + 512 x f32 logits (+0x800).
pub const ROW_OUT_BYTES: usize = 4096;

/// Vector load alignment in f32 elements (`LOAD4` issues `global_load_b128` = 4 x f32).
/// Callers MUST allocate at least `requiredLogitsElems(V, B)` floats for `logits` so the
/// final row's 128-bit vector load cannot read past the end of the buffer.
pub const LOGITS_VEC_ALIGN_ELEMS: usize = 4;

/// Maximum vocabulary size guaranteed not to wrap the kernel's packed u16x2 histogram
/// (`HIST[256][16]`: 16 lane-pairs x 65535 per u16 half-bin = 1,048,560).
pub const MAX_VOCAB_SIZE: u32 = 16 * 65535;

/// 32-byte kernarg ABI for `k_qsa_samp_topk` (`kernels/gfx1151/qsa_samp_topk.s`).
pub const QsaSampTopkKernarg = extern struct {
    logits_ptr: u64,
    out_buf_ptr: u64,
    vocab_size: u32,
    batch_size: u32,
    reserved_0: u32,
    reserved_1: u32,
};

comptime {
    if (@sizeOf(QsaSampTopkKernarg) != 32) @compileError("QsaSampTopkKernarg must be 32 bytes");
    if (@offsetOf(QsaSampTopkKernarg, "logits_ptr") != 0x00) @compileError("logits_ptr offset mismatch");
    if (@offsetOf(QsaSampTopkKernarg, "out_buf_ptr") != 0x08) @compileError("out_buf_ptr offset mismatch");
    if (@offsetOf(QsaSampTopkKernarg, "vocab_size") != 0x10) @compileError("vocab_size offset mismatch");
    if (@offsetOf(QsaSampTopkKernarg, "batch_size") != 0x14) @compileError("batch_size offset mismatch");
}

/// Declared binary contract for `k_qsa_samp_topk` on `gfx1151`.
pub const QSA_SAMP_TOPK_GFX1151_CONTRACT: hsaco.AsmKernelContract = .{
    .rel_path = "kernels/gfx1151/qsa_samp_topk.s",
    .chip = "gfx1151",
    .entry = "k_qsa_samp_topk",
    .lds_bytes = 17920,
    .kernarg_bytes = @sizeOf(QsaSampTopkKernarg),
    .vgpr_count = 80,
    .wave_size = 32,
    .fp_mode = .{
        .round_mode_32 = 0,
        .round_mode_16_64 = 0,
        .denorm_mode_32 = 3,
        .denorm_mode_16_64 = 3,
        .ieee_mode = false,
        .dx10_clamp = false,
    },
};

pub const PROVENANCE_HEADER = "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256";

pub const ProvenanceBlob = struct {
    local_path: []const u8,
    bytes: []const u8,
};

pub const ProvenancePin = struct {
    source_repo: []const u8,
    commit_sha: []const u8,
};

pub const ProvenanceError = error{
    MalformedProvenance,
    DuplicateProvenanceRow,
    UnknownProvenancePin,
    ProvenanceSha256Mismatch,
    UnprovenancedAssemblyFile,
    OrphanProvenanceRow,
};

/// Verify `PROVENANCE.tsv` pins every embedded assembly blob 1-to-1 with an exact
/// lowercase SHA-256 digest and an approved `(source_repo, commit_sha)` pin.
pub fn verifyProvenanceTsv(
    blobs: []const ProvenanceBlob,
    allowed_pins: []const ProvenancePin,
    tsv_bytes: []const u8,
) ProvenanceError!void {
    if (blobs.len > 256) return ProvenanceError.MalformedProvenance;
    var matched: [256]bool = @splat(false);
    var saw_header = false;
    var row_count: usize = 0;

    var lines = std.mem.splitScalar(u8, tsv_bytes, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (!saw_header) {
            if (!std.mem.eql(u8, line, PROVENANCE_HEADER)) return ProvenanceError.MalformedProvenance;
            saw_header = true;
            continue;
        }
        var cols = std.mem.splitScalar(u8, line, '\t');
        const local_path = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const source_repo = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const commit_sha = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const source_path = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const license = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const sha_hex = cols.next() orelse return ProvenanceError.MalformedProvenance;
        if (cols.next() != null) return ProvenanceError.MalformedProvenance;
        if (local_path.len == 0 or source_repo.len == 0 or commit_sha.len != 40 or
            source_path.len == 0 or sha_hex.len != 64 or license.len == 0)
        {
            return ProvenanceError.MalformedProvenance;
        }
        for (sha_hex) |ch| {
            const is_lower_hex = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f');
            if (!is_lower_hex) return ProvenanceError.MalformedProvenance;
        }

        var pin_ok = false;
        for (allowed_pins) |pin| {
            if (std.mem.eql(u8, pin.source_repo, source_repo) and
                std.mem.eql(u8, pin.commit_sha, commit_sha))
            {
                pin_ok = true;
                break;
            }
        }
        if (!pin_ok) return ProvenanceError.UnknownProvenancePin;

        var blob_idx: ?usize = null;
        for (blobs, 0..) |b, i| {
            if (std.mem.eql(u8, b.local_path, local_path)) {
                blob_idx = i;
                break;
            }
        }
        const bi = blob_idx orelse return ProvenanceError.OrphanProvenanceRow;
        if (matched[bi]) return ProvenanceError.DuplicateProvenanceRow;

        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(blobs[bi].bytes, &digest, .{});
        const actual_hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &actual_hex, sha_hex)) return ProvenanceError.ProvenanceSha256Mismatch;

        matched[bi] = true;
        row_count += 1;
    }

    if (!saw_header or row_count == 0) return ProvenanceError.MalformedProvenance;
    for (0..blobs.len) |i| {
        if (!matched[i]) return ProvenanceError.UnprovenancedAssemblyFile;
    }
}

pub const DispatchError = error{
    ZeroVocab,
    ZeroBatch,
    VocabExceedsHistogramLimit,
    UnpaddedLogitsBuffer,
    OutputTooSmall,
    OutOfMemory,
};

/// Minimum number of `f32` elements required in `logits` for `(V, B)`.
/// Because `k_qsa_samp_topk` indexes row `b` at `b * V` and reads 4-float (`global_load_b128`)
/// vectors whenever `4 * lane < V - tile_base`, the last row can read up to `alignForward(V, 4)`
/// floats from its base pointer. Unpadded buffers are refused fail-closed.
pub fn requiredLogitsElems(V: u32, B: u32) usize {
    if (B == 0 or V == 0) return 0;
    const v_usize: usize = @intCast(V);
    const b_usize: usize = @intCast(B);
    const padded_last = std.mem.alignForward(usize, v_usize, LOGITS_VEC_ALIGN_ELEMS);
    return (b_usize - 1) * v_usize + padded_last;
}

/// Validate launch dimensions and buffer sizes against the `k_qsa_samp_topk` hardware contract.
/// Returns `written_per_row = min(V, 512)`. When `V < 512`, slots `V..511` in `out_idx` and
/// `out_val` are left untouched by the kernel, so callers MUST check the returned count.
pub fn validateDispatch(
    V: u32,
    B: u32,
    logits_len: usize,
    out_idx_len: usize,
    out_val_len: usize,
) DispatchError!usize {
    if (V == 0) return DispatchError.ZeroVocab;
    if (B == 0) return DispatchError.ZeroBatch;
    if (V > MAX_VOCAB_SIZE) return DispatchError.VocabExceedsHistogramLimit;
    if (logits_len < requiredLogitsElems(V, B)) return DispatchError.UnpaddedLogitsBuffer;
    const min_out = @as(usize, B) * TOPK;
    if (out_idx_len < min_out or out_val_len < min_out) return DispatchError.OutputTooSmall;
    return @min(@as(usize, V), TOPK);
}

/// Exact NaN sanitization performed by `k_qsa_samp_topk` (`v_cmp_eq_f32` + `v_cndmask_b32 0xff800000`):
/// every NaN (quiet, signaling, positive, or negative) becomes `-inf` (`0xff800000`).
pub inline fn sanitizeLogit(x: f32) f32 {
    return if (x == x) x else @bitCast(@as(u32, 0xff80_0000));
}

/// Exact order-preserving u32 radix key (`OKEY` macro in `kernels/gfx1151/qsa_samp_topk.s`):
/// - NaN -> `-inf` (`0xff800000`) -> `0x007fffff` (ties with real `-inf`)
/// - `-0.0f` (`0x80000000`) -> `0x7fffffff`
/// - `+0.0f` (`0x00000000`) -> `0x80000000` (strictly greater than `-0.0f`)
/// - `+inf` (`0x7f800000`) -> `0xff800000`
pub inline fn orderedKey(x: f32) u32 {
    const bits: u32 = @bitCast(sanitizeLogit(x));
    const signed: i32 = @bitCast(bits);
    const mask: u32 = @as(u32, @bitCast(signed >> 31)) | 0x8000_0000;
    return bits ^ mask;
}

/// CPU reference for `k_qsa_samp_topk` (`kernels/gfx1151/qsa_samp_topk.s`).
/// Note: reference written from the assembly source; GPU parity on Strix Halo is unverified until PR 2.
///
/// Exact contract:
/// - Validates padding (`logits.len >= requiredLogitsElems(V, B)`) and refuses unpadded buffers.
/// - For each row `b in 0..B`:
///   - Selects the top `k = min(V, 512)` entries ordered by `(orderedKey(x) DESC, token_id ASC)`.
///   - Writes `(idx[0..k], val[0..k])` in **strictly ascending token ID order**, with NaNs
///     sanitized to `-inf` (`0xff800000`) in `val`.
///   - When `V < 512`, slots `V..511` are left **untouched** (caller must use returned `k`).
pub fn qsaSampTopkRef(
    allocator: std.mem.Allocator,
    logits: []const f32,
    V: u32,
    B: u32,
    out_idx: []u32,
    out_val: []f32,
) DispatchError!usize {
    const written = try validateDispatch(V, B, logits.len, out_idx.len, out_val.len);
    const v_usize: usize = @intCast(V);
    const b_usize: usize = @intCast(B);

    if (v_usize <= TOPK) {
        // Every element in 0..V-1 is selected in ascending token ID order; slots V..511 untouched.
        for (0..b_usize) |b| {
            const row_in = logits[b * v_usize .. b * v_usize + v_usize];
            const row_idx = out_idx[b * TOPK .. b * TOPK + TOPK];
            const row_val = out_val[b * TOPK .. b * TOPK + TOPK];
            for (0..v_usize) |i| {
                row_idx[i] = @intCast(i);
                row_val[i] = sanitizeLogit(row_in[i]);
            }
        }
        return written;
    }

    // 4-pass 8-bit MSB radix select mirroring `k_qsa_samp_topk.s` directly, then in-order gather.
    const keys = allocator.alloc(u32, v_usize) catch return DispatchError.OutOfMemory;
    defer allocator.free(keys);

    for (0..b_usize) |b| {
        const row_in = logits[b * v_usize .. b * v_usize + v_usize];
        const row_idx = out_idx[b * TOPK .. b * TOPK + TOPK];
        const row_val = out_val[b * TOPK .. b * TOPK + TOPK];

        for (0..v_usize) |i| {
            keys[i] = orderedKey(row_in[i]);
        }

        var prefix: u32 = 0;
        var mask: u32 = 0;
        var rank: u32 = TOPK;
        var pass: usize = 0;
        while (pass < 4) : (pass += 1) {
            const shift: u5 = @intCast(24 - pass * 8);
            var hist: [256]u32 = @splat(0);
            for (keys) |k| {
                if ((k & mask) == prefix) {
                    hist[(k >> shift) & 0xff] += 1;
                }
            }
            var suffix_sum: u32 = 0;
            var chosen_byte: u32 = 0;
            var bi: usize = 256;
            while (bi > 0) {
                bi -= 1;
                suffix_sum += hist[bi];
                if (suffix_sum >= rank) {
                    chosen_byte = @intCast(bi);
                    rank = rank - (suffix_sum - hist[bi]);
                    break;
                }
            }
            prefix |= chosen_byte << shift;
            mask |= @as(u32, 0xff) << shift;
        }

        const threshold = prefix;
        const ties_allowed = rank;

        // In-order gather: preserves strictly ascending token ID order.
        var slot: usize = 0;
        var ties_taken: u32 = 0;
        for (0..v_usize) |i| {
            const k = keys[i];
            if (k > threshold) {
                row_idx[slot] = @intCast(i);
                row_val[slot] = sanitizeLogit(row_in[i]);
                slot += 1;
            } else if (k == threshold and ties_taken < ties_allowed) {
                row_idx[slot] = @intCast(i);
                row_val[slot] = sanitizeLogit(row_in[i]);
                slot += 1;
                ties_taken += 1;
            }
        }
        std.debug.assert(slot == TOPK);
    }

    return written;
}

// ============================================================================
// Unit & Conformance Tests
// ============================================================================

fn naiveTopkOracle(
    allocator: std.mem.Allocator,
    row: []const f32,
    out_idx: []u32,
    out_val: []f32,
) !usize {
    const Pair = struct { id: u32, key: u32, val: f32 };
    const pairs = try allocator.alloc(Pair, row.len);
    defer allocator.free(pairs);
    for (row, 0..) |x, i| {
        pairs[i] = .{ .id = @intCast(i), .key = orderedKey(x), .val = sanitizeLogit(x) };
    }
    const cmpRank = struct {
        fn lt(_: void, a: Pair, b: Pair) bool {
            if (a.key != b.key) return a.key > b.key;
            return a.id < b.id;
        }
    }.lt;
    std.mem.sort(Pair, pairs, {}, cmpRank);
    const k = @min(row.len, TOPK);
    const top = pairs[0..k];
    const cmpId = struct {
        fn lt(_: void, a: Pair, b: Pair) bool {
            return a.id < b.id;
        }
    }.lt;
    std.mem.sort(Pair, top, {}, cmpId);
    for (top, 0..) |p, i| {
        out_idx[i] = p.id;
        out_val[i] = p.val;
    }
    return k;
}

test "rdna_sampling: manifest, backends.tsv, asm_contracts.tsv, and PROVENANCE.tsv conformance" {
    const a = std.testing.allocator;

    // Package manifest and backends.tsv.
    try std.testing.expect(std.mem.indexOf(u8, PACKAGE_MANIFEST, "name: quickgroup-rdna-sampling") != null);
    try std.testing.expect(std.mem.indexOf(u8, NOTICE_TEXT, "ROCm/plasm") != null);
    try std.testing.expect(std.mem.indexOf(u8, NOTICE_TEXT, "MIT License") != null);

    const b_rows = try common_header.backends_tsv.parseAllAlloc(a, BACKENDS_MANIFEST);
    defer a.free(b_rows);
    try std.testing.expectEqual(@as(usize, 1), b_rows.len);
    try std.testing.expectEqualStrings("kernels/gfx1151/qsa_samp_topk.s", b_rows[0].rel_path);
    try std.testing.expect(b_rows[0].backends.hip and !b_rows[0].backends.metal and !b_rows[0].backends.cuda and !b_rows[0].backends.rdna4_hsa);
    try std.testing.expectEqual(common_header.backends_tsv.UnitMathMode.precise, b_rows[0].math_mode);

    // asm_contracts.tsv matches the comptime Zig contract exactly.
    const c_rows = try hsaco.parseAsmContractsAlloc(a, ASM_CONTRACTS_MANIFEST);
    defer a.free(c_rows);
    try std.testing.expectEqual(@as(usize, 1), c_rows.len);
    try std.testing.expectEqualStrings(QSA_SAMP_TOPK_GFX1151_CONTRACT.rel_path, c_rows[0].rel_path);
    try std.testing.expectEqualStrings(QSA_SAMP_TOPK_GFX1151_CONTRACT.chip, c_rows[0].chip);
    try std.testing.expectEqualStrings(QSA_SAMP_TOPK_GFX1151_CONTRACT.entry, c_rows[0].entry);
    try std.testing.expectEqual(QSA_SAMP_TOPK_GFX1151_CONTRACT.lds_bytes, c_rows[0].lds_bytes);
    try std.testing.expectEqual(QSA_SAMP_TOPK_GFX1151_CONTRACT.kernarg_bytes, c_rows[0].kernarg_bytes);
    try std.testing.expectEqual(QSA_SAMP_TOPK_GFX1151_CONTRACT.vgpr_count, c_rows[0].vgpr_count);
    try std.testing.expectEqual(QSA_SAMP_TOPK_GFX1151_CONTRACT.wave_size, c_rows[0].wave_size);
    try std.testing.expect(QSA_SAMP_TOPK_GFX1151_CONTRACT.fp_mode.eql(c_rows[0].fp_mode));
    try std.testing.expect(c_rows[0].fp_mode.isPreciseCompatible());

    // PROVENANCE.tsv SHA-256 verification (positive + red-first tampered blob, bad pin, orphan, missing mutants).
    const blobs = [_]ProvenanceBlob{
        .{ .local_path = "kernels/gfx1151/qsa_samp_topk.s", .bytes = QSA_SAMP_TOPK_GFX1151_ASM },
    };
    const pins = [_]ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = PIN_PLASM_PR104 },
    };
    try verifyProvenanceTsv(&blobs, &pins, PROVENANCE_MANIFEST);

    var mutated = try a.dupe(u8, QSA_SAMP_TOPK_GFX1151_ASM);
    defer a.free(mutated);
    mutated[0] ^= 0x01;
    const bad_blobs = [_]ProvenanceBlob{
        .{ .local_path = "kernels/gfx1151/qsa_samp_topk.s", .bytes = mutated },
    };
    try std.testing.expectError(
        ProvenanceError.ProvenanceSha256Mismatch,
        verifyProvenanceTsv(&bad_blobs, &pins, PROVENANCE_MANIFEST),
    );
    const bad_pins = [_]ProvenancePin{
        .{ .source_repo = "ROCm/plasm", .commit_sha = "0000000000000000000000000000000000000000" },
    };
    try std.testing.expectError(
        ProvenanceError.UnknownProvenancePin,
        verifyProvenanceTsv(&blobs, &bad_pins, PROVENANCE_MANIFEST),
    );
    const extra_blobs = [_]ProvenanceBlob{
        .{ .local_path = "kernels/gfx1151/qsa_samp_topk.s", .bytes = QSA_SAMP_TOPK_GFX1151_ASM },
        .{ .local_path = "kernels/gfx1151/unlisted.s", .bytes = "s_endpgm\n" },
    };
    try std.testing.expectError(
        ProvenanceError.UnprovenancedAssemblyFile,
        verifyProvenanceTsv(&extra_blobs, &pins, PROVENANCE_MANIFEST),
    );
    try std.testing.expectError(
        ProvenanceError.OrphanProvenanceRow,
        verifyProvenanceTsv(&.{}, &pins, PROVENANCE_MANIFEST),
    );
}

test "rdna_sampling: validateDispatch refuses unpadded V%4!=0 buffers and bad shapes" {
    try std.testing.expectEqual(@as(usize, 516), requiredLogitsElems(513, 1));
    try std.testing.expectEqual(@as(usize, 513 + 516), requiredLogitsElems(513, 2));
    try std.testing.expectEqual(@as(usize, 1024), requiredLogitsElems(512, 2));
    try std.testing.expectEqual(@as(usize, 20), requiredLogitsElems(17, 1));

    var idx_buf: [TOPK * 2]u32 = undefined;
    var val_buf: [TOPK * 2]f32 = undefined;
    var unpadded: [513]f32 = @splat(0.0);
    var padded: [516]f32 = @splat(0.0);

    try std.testing.expectError(
        DispatchError.UnpaddedLogitsBuffer,
        qsaSampTopkRef(std.testing.allocator, &unpadded, 513, 1, idx_buf[0..TOPK], val_buf[0..TOPK]),
    );
    const written = try qsaSampTopkRef(std.testing.allocator, &padded, 513, 1, idx_buf[0..TOPK], val_buf[0..TOPK]);
    try std.testing.expectEqual(@as(usize, 512), written);

    try std.testing.expectError(DispatchError.ZeroVocab, validateDispatch(0, 1, 512, TOPK, TOPK));
    try std.testing.expectError(DispatchError.ZeroBatch, validateDispatch(512, 0, 512, TOPK, TOPK));
    try std.testing.expectError(DispatchError.VocabExceedsHistogramLimit, validateDispatch(MAX_VOCAB_SIZE + 1, 1, MAX_VOCAB_SIZE + 4, TOPK, TOPK));
    try std.testing.expectError(DispatchError.OutputTooSmall, validateDispatch(512, 1, 512, 511, TOPK));
}

test "rdna_sampling: qsaSampTopkRef matches naive sort oracle across ties, +/-0, NaN, +/-inf, subnormals, and short rows" {
    const a = std.testing.allocator;

    // 1. Short row (V = 17 < 512, padded to 20 floats): slots 0..16 written in ascending ID order,
    //    NaN sanitized to -inf, slots 17..511 strictly untouched.
    {
        var logits: [20]f32 = @splat(99.0);
        for (0..17) |i| logits[i] = @as(f32, @floatFromInt(i)) - 8.0;
        logits[3] = std.math.nan(f32);
        logits[7] = @bitCast(@as(u32, 0x8000_0000)); // -0.0
        logits[8] = 0.0; // +0.0

        var out_idx: [TOPK]u32 = @splat(0xDEAD_BEEF);
        var out_val: [TOPK]f32 = @splat(@bitCast(@as(u32, 0x7F7F_FFFF)));
        const k = try qsaSampTopkRef(a, &logits, 17, 1, &out_idx, &out_val);
        try std.testing.expectEqual(@as(usize, 17), k);
        for (0..17) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(i)), out_idx[i]);
            if (i == 3) {
                try std.testing.expectEqual(@as(u32, 0xff80_0000), @as(u32, @bitCast(out_val[i])));
            } else {
                try std.testing.expectEqual(@as(u32, @bitCast(logits[i])), @as(u32, @bitCast(out_val[i])));
            }
        }
        // Slots 17..511 untouched.
        for (17..TOPK) |i| {
            try std.testing.expectEqual(@as(u32, 0xDEAD_BEEF), out_idx[i]);
            try std.testing.expectEqual(@as(u32, 0x7F7F_FFFF), @as(u32, @bitCast(out_val[i])));
        }
    }

    // 2. +0.0 strictly beats -0.0, NaN ties with -inf by ascending ID, ties broken by ascending ID.
    {
        const V: u32 = 1024;
        var logits: [V]f32 = @splat(@bitCast(@as(u32, 0xff80_0000))); // -inf
        // Put 200 NaNs at low indices 0..199, 100 -0.0s at 300..399, 512 +0.0s at 500..1011.
        for (0..200) |i| logits[i] = @bitCast(@as(u32, 0x7fc0_0001 + @as(u32, @intCast(i)))); // distinct NaNs
        for (300..400) |i| logits[i] = @bitCast(@as(u32, 0x8000_0000)); // -0.0
        for (500..1012) |i| logits[i] = 0.0; // +0.0 (512 of them)

        var got_idx: [TOPK]u32 = undefined;
        var got_val: [TOPK]f32 = undefined;
        var ref_idx: [TOPK]u32 = undefined;
        var ref_val: [TOPK]f32 = undefined;
        _ = try qsaSampTopkRef(a, &logits, V, 1, &got_idx, &got_val);
        _ = try naiveTopkOracle(a, &logits, &ref_idx, &ref_val);

        for (0..TOPK) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(500 + i)), got_idx[i]);
            try std.testing.expectEqual(@as(u32, 0x0000_0000), @as(u32, @bitCast(got_val[i])));
            try std.testing.expectEqual(ref_idx[i], got_idx[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(ref_val[i])), @as(u32, @bitCast(got_val[i])));
        }

        // Now test NaN + -inf tie-breaking: set everything to -inf except 300 NaNs at 0..299
        // and 100 real values at 900..999; top-512 must take 900..999 (100) + 0..411 (300 NaNs -> -inf
        // + 112 real -infs), all in ascending ID order.
        @memset(&logits, @bitCast(@as(u32, 0xff80_0000)));
        for (0..300) |i| logits[i] = @bitCast(@as(u32, 0xffc0_0001)); // negative NaN
        for (900..1000) |i| logits[i] = -100.0;
        _ = try qsaSampTopkRef(a, &logits, V, 1, &got_idx, &got_val);
        _ = try naiveTopkOracle(a, &logits, &ref_idx, &ref_val);
        for (0..TOPK) |i| {
            try std.testing.expectEqual(ref_idx[i], got_idx[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(ref_val[i])), @as(u32, @bitCast(got_val[i])));
            if (got_idx[i] < 300) {
                // Sanitized NaN stored as -inf bits.
                try std.testing.expectEqual(@as(u32, 0xff80_0000), @as(u32, @bitCast(got_val[i])));
            }
        }
    }

    // 3. Multi-row (B = 3, V = 2051 -> non-multiple of 4, padded to 2*2051 + 2052) with mixed
    //    specials (subnormals, +inf, -inf, NaN, repeated ties, random bits).
    {
        const V: u32 = 2051;
        const B: u32 = 3;
        const total = requiredLogitsElems(V, B);
        const logits = try a.alloc(f32, total);
        defer a.free(logits);
        @memset(logits, 12345.0); // sentinel in tail padding (must never be selected)

        var prng = std.Random.DefaultPrng.init(0x2026_1221_1151);
        const rng = prng.random();
        for (0..B) |b| {
            const row = logits[b * V .. b * V + V];
            for (row, 0..) |*slot, i| {
                const kind = i % 19;
                slot.* = switch (kind) {
                    0 => @bitCast(@as(u32, 0x0000_0001)), // smallest +subnormal
                    1 => @bitCast(@as(u32, 0x8000_0001)), // largest -subnormal
                    2 => 0.0,
                    3 => @bitCast(@as(u32, 0x8000_0000)), // -0.0
                    4 => std.math.inf(f32),
                    5 => -std.math.inf(f32),
                    6 => std.math.nan(f32),
                    7 => 3.5, // frequent tie value
                    else => (rng.float(f32) - 0.5) * 40.0,
                };
            }
        }

        const got_idx = try a.alloc(u32, B * TOPK);
        defer a.free(got_idx);
        const got_val = try a.alloc(f32, B * TOPK);
        defer a.free(got_val);
        var ref_idx: [TOPK]u32 = undefined;
        var ref_val: [TOPK]f32 = undefined;

        const k = try qsaSampTopkRef(a, logits, V, B, got_idx, got_val);
        try std.testing.expectEqual(@as(usize, TOPK), k);

        for (0..B) |b| {
            const row = logits[b * V .. b * V + V];
            _ = try naiveTopkOracle(a, row, &ref_idx, &ref_val);
            for (0..TOPK) |i| {
                try std.testing.expectEqual(ref_idx[i], got_idx[b * TOPK + i]);
                try std.testing.expectEqual(@as(u32, @bitCast(ref_val[i])), @as(u32, @bitCast(got_val[b * TOPK + i])));
                if (i > 0) {
                    try std.testing.expect(got_idx[b * TOPK + i - 1] < got_idx[b * TOPK + i]);
                }
            }
        }
    }

    // 4. Strict totalOrder monotonicity of `orderedKey` across all IEEE-754 special classes.
    {
        const ordered_vals = [_]f32{
            -std.math.inf(f32),
            -std.math.floatMax(f32),
            -1.0,
            -std.math.floatMin(f32),
            @bitCast(@as(u32, 0x807f_ffff)), // -max_subnormal
            @bitCast(@as(u32, 0x8000_0001)), // -min_subnormal
            @bitCast(@as(u32, 0x8000_0000)), // -0.0
            0.0, // +0.0
            @bitCast(@as(u32, 0x0000_0001)), // +min_subnormal
            @bitCast(@as(u32, 0x007f_ffff)), // +max_subnormal
            std.math.floatMin(f32),
            1.0,
            std.math.floatMax(f32),
            std.math.inf(f32),
        };
        for (1..ordered_vals.len) |i| {
            try std.testing.expect(orderedKey(ordered_vals[i - 1]) < orderedKey(ordered_vals[i]));
        }
        // Quiet NaN, negative NaN, and signaling NaN all map to `-inf`'s exact key.
        const neg_inf_key = orderedKey(-std.math.inf(f32));
        try std.testing.expectEqual(neg_inf_key, orderedKey(@bitCast(@as(u32, 0x7fc0_0000))));
        try std.testing.expectEqual(neg_inf_key, orderedKey(@bitCast(@as(u32, 0xffc0_0001))));
        try std.testing.expectEqual(neg_inf_key, orderedKey(@bitCast(@as(u32, 0x7f80_0001))));
    }

    // 5. All-equal input (V = 2048): lowest 512 IDs (0..511) must win in ascending ID order.
    {
        const V: u32 = 2048;
        var logits: [V]f32 = @splat(3.1415927);
        var got_idx: [TOPK]u32 = undefined;
        var got_val: [TOPK]f32 = undefined;
        const k = try qsaSampTopkRef(a, &logits, V, 1, &got_idx, &got_val);
        try std.testing.expectEqual(@as(usize, TOPK), k);
        for (0..TOPK) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(i)), got_idx[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(logits[0])), @as(u32, @bitCast(got_val[i])));
        }
    }

    // 6. Exact boundary V = 512 and minimal short row V = 1 (padded to 4 floats).
    {
        var logits512: [512]f32 = undefined;
        for (0..512) |i| logits512[i] = @as(f32, @floatFromInt(512 - i));
        logits512[10] = std.math.nan(f32);
        var idx512: [TOPK]u32 = undefined;
        var val512: [TOPK]f32 = undefined;
        const k512 = try qsaSampTopkRef(a, &logits512, 512, 1, &idx512, &val512);
        try std.testing.expectEqual(@as(usize, 512), k512);
        for (0..512) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(i)), idx512[i]);
            const want: u32 = if (i == 10) 0xff80_0000 else @bitCast(logits512[i]);
            try std.testing.expectEqual(want, @as(u32, @bitCast(val512[i])));
        }

        var logits1 = [_]f32{ -0.0, 99.0, 99.0, 99.0 };
        var idx1: [TOPK]u32 = @splat(0xCAFE_BABE);
        var val1: [TOPK]f32 = @splat(7.0);
        const k1 = try qsaSampTopkRef(a, &logits1, 1, 1, &idx1, &val1);
        try std.testing.expectEqual(@as(usize, 1), k1);
        try std.testing.expectEqual(@as(u32, 0), idx1[0]);
        try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(val1[0])));
        for (1..TOPK) |i| {
            try std.testing.expectEqual(@as(u32, 0xCAFE_BABE), idx1[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 7.0))), @as(u32, @bitCast(val1[i])));
        }
    }

    // 7. Boundary tie across the 512th cutoff: 500 elements > 1.0, 50 elements == 1.0, rest < 1.0.
    //    Must take all 500 > 1.0 plus the 12 lowest-ID elements == 1.0, all in ascending ID order.
    {
        const V: u32 = 1200;
        var logits: [V]f32 = @splat(-5.0);
        for (0..50) |j| logits[100 + j * 10] = 1.0; // 50 ties at 100, 110, ..., 590
        for (0..500) |j| logits[650 + j] = 2.0 + @as(f32, @floatFromInt(j)) * 0.001; // 500 strictly greater at 650..1149

        var got_idx: [TOPK]u32 = undefined;
        var got_val: [TOPK]f32 = undefined;
        var ref_idx: [TOPK]u32 = undefined;
        var ref_val: [TOPK]f32 = undefined;
        _ = try qsaSampTopkRef(a, &logits, V, 1, &got_idx, &got_val);
        _ = try naiveTopkOracle(a, &logits, &ref_idx, &ref_val);
        for (0..TOPK) |i| {
            try std.testing.expectEqual(ref_idx[i], got_idx[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(ref_val[i])), @as(u32, @bitCast(got_val[i])));
        }
        // First 12 slots must be the 12 lowest tie IDs: 100, 110, ..., 210.
        for (0..12) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(100 + i * 10)), got_idx[i]);
        }
        // Remaining 500 slots must be 650..1149.
        for (0..500) |i| {
            try std.testing.expectEqual(@as(u32, @intCast(650 + i)), got_idx[12 + i]);
        }
    }
}
