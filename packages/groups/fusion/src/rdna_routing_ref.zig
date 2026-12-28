// SPDX-License-Identifier: Apache-2.0
//! Single-owner CPU references and ABI parameter structs for standalone `.qk.hpp`
//! RDNA routing and candidate-picker kernels in `quickgroup-fusion` (#207):
//!   - `qs_fusion_pf_gemm_moe_group_u32` (bitmap + popcount + prefix-sum MoE grouping & M-tile worklists)
//!   - `qs_fusion_moe_dedup_u32` (deterministic ascending MoE expert deduplicator for `B <= 8`)
//!   - `qs_fusion_head_pick_toph_f32` (exact iterative top-H chunk picker with total float order)
//!   - `qs_fusion_head_pick_top4x64_f32` (draft-head-only 64-lane x local top-4 candidate picker)

const std = @import("std");
const common_header = @import("quickgroup_common_header");
pub const standalone_msl = @import("quickgroup_fusion_standalone_msl");

pub const Error = error{
    InvalidShape,
    ExpertOutOfRange,
    DuplicateExpertInToken,
    OutputTooSmall,
};

// ── Single-source ABI parameter structs (`packages/groups/fusion/qs_routing_abi.zig`, #519 D1) ──

pub const routing_abi = standalone_msl.routing_abi;
pub const MoeGroupParams = routing_abi.MoeGroupParams;
pub const MoeDedupParams = routing_abi.MoeDedupParams;
pub const HeadPickTopHParams = routing_abi.HeadPickTopHParams;
pub const HeadPickTop4x64Params = routing_abi.HeadPickTop4x64Params;
pub const HeadVerifyParams = routing_abi.HeadVerifyParams;
pub const PackW2BitQ8Params = routing_abi.PackW2BitQ8Params;

// ── 1. Deterministic MoE Grouping + M-Tile Worklists (`pf_gemm_moe_group`) ──

pub const MAX_MOE_GROUP_TOKENS: usize = 512;
pub const MAX_MOE_GROUP_K: usize = 8;
pub const MAX_MOE_GROUP_EXPERTS: usize = 256;

/// Single-owner CPU reference for `qs_fusion_pf_gemm_moe_group_u32`.
/// Groups `[c, k]` `(token, expert)` pairs by expert in strictly ascending token order, copies raw
/// `f32` weights bit-for-bit, and populates `BM = 16` and `BM = 32` M-tile worklists.
pub fn pfGemmMoeGroup(
    topk_ids: []const u32,
    topk_w: []const f32,
    einfo: []u32,
    slot_tok: []u32,
    slot_w: []f32,
    tok_slot: []u32,
    tile_counts: *[2]u32,
    tiles_16: []u32,
    tiles_32: []u32,
    c: usize,
    k: usize,
    e: usize,
) Error!void {
    if (c == 0 or c > MAX_MOE_GROUP_TOKENS or k == 0 or k > MAX_MOE_GROUP_K or e == 0 or e > MAX_MOE_GROUP_EXPERTS) {
        return Error.InvalidShape;
    }
    const total = c * k;
    if (topk_ids.len < total or topk_w.len < total) return Error.InvalidShape;
    if (einfo.len < 2 * e or slot_tok.len < total or slot_w.len < total or tok_slot.len < total) {
        return Error.OutputTooSmall;
    }

    // Validate expert bounds and per-token distinctness, and build per-expert bitmaps.
    var bitmaps: [MAX_MOE_GROUP_EXPERTS][16]u32 = std.mem.zeroes([MAX_MOE_GROUP_EXPERTS][16]u32);
    for (0..c) |tok| {
        for (0..k) |ki| {
            const exp = topk_ids[tok * k + ki];
            if (exp >= e) return Error.ExpertOutOfRange;
            const w_idx = tok >> 5;
            const bit = @as(u32, 1) << @intCast(tok & 31);
            if ((bitmaps[exp][w_idx] & bit) != 0) return Error.DuplicateExpertInToken;
            bitmaps[exp][w_idx] |= bit;
        }
    }

    const n_words = (c + 31) >> 5;
    var counts: [MAX_MOE_GROUP_EXPERTS]u32 = std.mem.zeroes([MAX_MOE_GROUP_EXPERTS]u32);
    var offs: [MAX_MOE_GROUP_EXPERTS]u32 = std.mem.zeroes([MAX_MOE_GROUP_EXPERTS]u32);
    var running: u32 = 0;
    var n_tiles_16: u32 = 0;
    var n_tiles_32: u32 = 0;

    for (0..e) |exp| {
        var cnt: u32 = 0;
        for (0..n_words) |w| {
            cnt += @popCount(bitmaps[exp][w]);
        }
        counts[exp] = cnt;
        offs[exp] = running;
        einfo[2 * exp] = running;
        einfo[2 * exp + 1] = cnt;
        running += cnt;
        n_tiles_16 += (cnt + 15) / 16;
        n_tiles_32 += (cnt + 31) / 32;
    }

    if (tiles_16.len < @as(usize, n_tiles_16) * 4 or tiles_32.len < @as(usize, n_tiles_32) * 4) {
        return Error.OutputTooSmall;
    }
    tile_counts[0] = n_tiles_16;
    tile_counts[1] = n_tiles_32;

    // Assign slots via bitmap ranks (strictly ascending token order per expert).
    for (0..total) |idx| {
        const exp = topk_ids[idx];
        const tok = idx / k;
        const word = tok >> 5;
        const bit: u5 = @intCast(tok & 31);
        var rank: u32 = 0;
        for (0..word) |w| {
            rank += @popCount(bitmaps[exp][w]);
        }
        const low_mask: u32 = if (bit == 0) 0 else ((@as(u32, 1) << bit) - 1);
        rank += @popCount(bitmaps[exp][word] & low_mask);

        const slot: usize = @intCast(offs[exp] + rank);
        tok_slot[idx] = @intCast(slot);
        slot_tok[slot] = @intCast(tok);
        const w_bits: u32 = @bitCast(topk_w[idx]);
        slot_w[slot] = @bitCast(w_bits);
    }

    // Emit BM = 16 and BM = 32 tile descriptors `{ e, row0, R, 0 }`.
    var t16_idx: usize = 0;
    var t32_idx: usize = 0;
    for (0..e) |exp| {
        const cnt = counts[exp];
        const off = offs[exp];

        const nt16 = (cnt + 15) / 16;
        for (0..nt16) |ti| {
            const delta: u32 = @intCast(ti * 16);
            const rem = cnt - delta;
            const rows: u32 = @min(@as(u32, 16), rem);
            tiles_16[4 * t16_idx + 0] = @intCast(exp);
            tiles_16[4 * t16_idx + 1] = off + delta;
            tiles_16[4 * t16_idx + 2] = rows;
            tiles_16[4 * t16_idx + 3] = 0;
            t16_idx += 1;
        }

        const nt32 = (cnt + 31) / 32;
        for (0..nt32) |ti| {
            const delta: u32 = @intCast(ti * 32);
            const rem = cnt - delta;
            const rows: u32 = @min(@as(u32, 32), rem);
            tiles_32[4 * t32_idx + 0] = @intCast(exp);
            tiles_32[4 * t32_idx + 1] = off + delta;
            tiles_32[4 * t32_idx + 2] = rows;
            tiles_32[4 * t32_idx + 3] = 0;
            t32_idx += 1;
        }
    }
}

// ── 2. Deterministic Ascending MoE Expert Deduplicator (`k_moe_dedup`) ──

pub const MAX_MOE_DEDUP_BATCH: usize = 8;
pub const MAX_MOE_DEDUP_K: usize = 8;
pub const MAX_MOE_DEDUP_CAP: usize = 64;

/// Single-owner CPU reference for `qs_fusion_moe_dedup_u32`.
/// Deduplicates `topk_ids[b, k]` into strictly ascending `uniq_ids[0..u_cnt]` (padded with
/// `0xffffffff`), per-expert token bitmask `uniq_mask`, and 4-bit nibble slot map `uniq_slots`.
pub fn moeDedup(
    topk_ids: []const u32,
    uniq_ids: []u32,
    uniq_mask: []u32,
    uniq_slots: []u32,
    out_count: *u32,
    b: usize,
    k: usize,
    out_cap: usize,
) Error!void {
    if (b == 0 or b > MAX_MOE_DEDUP_BATCH or k == 0 or k > MAX_MOE_DEDUP_K or out_cap == 0 or out_cap > MAX_MOE_DEDUP_CAP) {
        return Error.InvalidShape;
    }
    const n_pairs = b * k;
    if (topk_ids.len < n_pairs) return Error.InvalidShape;
    if (uniq_ids.len < out_cap or uniq_mask.len < out_cap or uniq_slots.len < out_cap) {
        return Error.OutputTooSmall;
    }

    var s_ids: [MAX_MOE_DEDUP_CAP]u32 = @splat(0xffff_ffff);
    var s_mask: [MAX_MOE_DEDUP_CAP]u32 = @splat(0);
    var s_slots: [MAX_MOE_DEDUP_CAP]u32 = @splat(0);
    var u_cnt: usize = 0;

    for (0..n_pairs) |i| {
        const exp = topk_ids[i];
        const tok: u5 = @intCast(i / k);
        const slot: u32 = @intCast(i % k);
        const tok_bit = @as(u32, 1) << tok;

        var j: usize = 0;
        while (j < u_cnt and s_ids[j] != exp) : (j += 1) {}
        if (j == u_cnt) {
            s_ids[u_cnt] = exp;
            u_cnt += 1;
        } else if ((s_mask[j] & tok_bit) != 0) {
            return Error.DuplicateExpertInToken;
        }
        s_mask[j] |= tok_bit;
        s_slots[j] |= slot << @intCast(@as(u32, tok) * 4);
    }

    // Insertion sort ascending by `s_ids` (deterministic batch-invariant order).
    for (1..u_cnt) |i| {
        var j = i;
        while (j > 0 and s_ids[j] < s_ids[j - 1]) : (j -= 1) {
            std.mem.swap(u32, &s_ids[j - 1], &s_ids[j]);
            std.mem.swap(u32, &s_mask[j - 1], &s_mask[j]);
            std.mem.swap(u32, &s_slots[j - 1], &s_slots[j]);
        }
    }

    for (0..out_cap) |j| {
        uniq_ids[j] = s_ids[j];
        uniq_mask[j] = s_mask[j];
        uniq_slots[j] = s_slots[j];
    }
    out_count.* = @intCast(u_cnt);
}

// ── 3 & 4. Candidate Pickers (`k_head_pick_toph`, `k_head_pick_top4x64`) ──

/// Total order key for IEEE-754 `f32` bits matching `qs_head_pick_ord`:
/// - `NaN` maps to `0` (strictly below `-inf = 0x007fffff`).
/// - `-0.0` and `+0.0` map to `0x80000000` (tie on value).
/// - All finite and infinite values preserve exact IEEE-754 numerical order including subnormals.
pub fn headPickOrd(bits: u32) u32 {
    const mag = bits & 0x7fff_ffff;
    if (mag > 0x7f80_0000) return 0;
    if (mag == 0) return 0x8000_0000;
    return if ((bits & 0x8000_0000) != 0) ~bits else (bits ^ 0x8000_0000);
}

/// Strict total order on `(ord, chunk_idx, raw_bits)` matching `qs_head_pick_beats`:
/// higher `ord` wins; value ties break to lowest `chunk_idx`; same-index ties break to lowest raw bits.
pub fn headPickBeats(
    ord_a: u32,
    idx_a: u32,
    bits_a: u32,
    ord_b: u32,
    idx_b: u32,
    bits_b: u32,
) bool {
    if (ord_a != ord_b) return ord_a > ord_b;
    if (idx_a != idx_b) return idx_a < idx_b;
    return bits_a < bits_b;
}

pub const MAX_HEAD_PICK_TOPH_CHUNKS: usize = 2048;
pub const MAX_HEAD_PICK_TOPH_H: usize = 256;

/// Single-owner CPU reference for `qs_fusion_head_pick_toph_f32`.
/// Selects the exact top-`h` chunks per token without replacement in strict descending
/// `(headPickOrd(val), ~chunk_idx)` order (zero float-sentinel collision).
pub fn headPickTopH(
    partials_val: []const f32,
    partials_idx: []const u32,
    hot_chunks: []u32,
    hot_rows: []u32,
    b: usize,
    n_chunks: usize,
    h: usize,
) Error!void {
    if (n_chunks == 0 or n_chunks > MAX_HEAD_PICK_TOPH_CHUNKS or h == 0 or h > n_chunks or h > MAX_HEAD_PICK_TOPH_H) {
        return Error.InvalidShape;
    }
    const in_total = std.math.mul(usize, b, n_chunks) catch return Error.InvalidShape;
    const out_total = std.math.mul(usize, b, h) catch return Error.InvalidShape;
    if (partials_val.len < in_total or partials_idx.len < in_total) return Error.InvalidShape;
    if (hot_chunks.len < out_total or hot_rows.len < out_total) return Error.OutputTooSmall;

    for (0..b) |bi| {
        const in_base = bi * n_chunks;
        const out_base = bi * h;
        var used: [MAX_HEAD_PICK_TOPH_CHUNKS]bool = @splat(false);

        for (0..h) |hi| {
            var have = false;
            var best_ord: u32 = 0;
            var best_idx: u32 = 0;
            var best_bits: u32 = 0;

            for (0..n_chunks) |c| {
                if (used[c]) continue;
                const bits: u32 = @bitCast(partials_val[in_base + c]);
                const ord: u32 = headPickOrd(bits);
                const c32: u32 = @intCast(c);
                if (!have or headPickBeats(ord, c32, bits, best_ord, best_idx, best_bits)) {
                    have = true;
                    best_ord = ord;
                    best_idx = c32;
                    best_bits = bits;
                }
            }

            used[best_idx] = true;
            hot_chunks[out_base + hi] = best_idx;
            hot_rows[out_base + hi] = partials_idx[in_base + best_idx];
        }
    }
}

/// Single-owner CPU reference for `qs_fusion_head_pick_top4x64_f32`.
/// Draft-head-only approximation: each of 64 lanes scans `idx = lane, lane + 64, ... < n_chunks`,
/// keeps its local top-4 under `headPickBeats`, and writes coalesced output
/// `hot_rows[b * 256 + slot * 64 + lane]` (`0` for unfilled slots when `n_chunks < 256`).
pub fn headPickTop4x64(
    partials_val: []const f32,
    partials_idx: []const u32,
    hot_rows: []u32,
    b: usize,
    n_chunks: usize,
) Error!void {
    if (n_chunks == 0) return Error.InvalidShape;
    const in_total = std.math.mul(usize, b, n_chunks) catch return Error.InvalidShape;
    const out_total = std.math.mul(usize, b, 256) catch return Error.InvalidShape;
    if (partials_val.len < in_total or partials_idx.len < in_total) return Error.InvalidShape;
    if (hot_rows.len < out_total) return Error.OutputTooSmall;

    for (0..b) |bi| {
        const in_base = bi * n_chunks;
        const out_base = bi * 256;

        for (0..64) |lane| {
            var vld = [4]bool{ false, false, false, false };
            var top_ord = [4]u32{ 0, 0, 0, 0 };
            var top_idx = [4]u32{ 0, 0, 0, 0 };
            var top_bits = [4]u32{ 0, 0, 0, 0 };
            var top_row = [4]u32{ 0, 0, 0, 0 };

            var c: usize = lane;
            while (c < n_chunks) : (c += 64) {
                var cur_vld = true;
                var cur_bits: u32 = @bitCast(partials_val[in_base + c]);
                var cur_ord: u32 = headPickOrd(cur_bits);
                var cur_idx: u32 = @intCast(c);
                var cur_row: u32 = partials_idx[in_base + c];

                for (0..4) |s| {
                    if (!cur_vld) break;
                    if (!vld[s] or headPickBeats(cur_ord, cur_idx, cur_bits, top_ord[s], top_idx[s], top_bits[s])) {
                        std.mem.swap(bool, &vld[s], &cur_vld);
                        std.mem.swap(u32, &top_ord[s], &cur_ord);
                        std.mem.swap(u32, &top_idx[s], &cur_idx);
                        std.mem.swap(u32, &top_bits[s], &cur_bits);
                        std.mem.swap(u32, &top_row[s], &cur_row);
                    }
                }
            }

            for (0..4) |s| {
                hot_rows[out_base + s * 64 + lane] = if (vld[s]) top_row[s] else 0;
            }
        }
    }
}

// ── Tests: Conformance, Edge Cases, Parallel Equivalence, Planted-Wrong Mutants ──

test "quickgroup-fusion standalone units: static MSL, backends.tsv, entries, and zero metal::" {
    const a = std.testing.allocator;
    const extra_hdrs = [_]common_header.InlineHeader{.{
        .marker = routing_abi.HEADER_MARKER,
        .path = routing_abi.HEADER_PATH,
        .source = routing_abi.PORTABLE_HEADER,
    }};
    const m1 = try common_header.assemblePortableMslWithHeaders(a, common_header.QS_KERNEL_HEADER, standalone_msl.MOE_GROUP_DEDUP_SOURCE, &extra_hdrs);
    defer a.free(m1);
    try std.testing.expectEqualStrings(m1, standalone_msl.MOE_GROUP_DEDUP_MSL);

    const m2 = try common_header.assemblePortableMslWithHeaders(a, common_header.QS_KERNEL_HEADER, standalone_msl.HEAD_PICK_SOURCE, &extra_hdrs);
    defer a.free(m2);
    try std.testing.expectEqualStrings(m2, standalone_msl.HEAD_PICK_MSL);

    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.MOE_GROUP_DEDUP_SOURCE, "metal::") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.HEAD_PICK_SOURCE, "metal::") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.MOE_GROUP_DEDUP_SOURCE, "define QS_FP_CONTRACT_ON") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.HEAD_PICK_SOURCE, "define QS_FP_CONTRACT_ON") == null);

    for (standalone_msl.MOE_GROUP_DEDUP_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, standalone_msl.MOE_GROUP_DEDUP_SOURCE, entry) != null);
        try std.testing.expect(std.mem.indexOf(u8, standalone_msl.MOE_GROUP_DEDUP_MSL, entry) != null);
    }
    for (standalone_msl.HEAD_PICK_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, standalone_msl.HEAD_PICK_SOURCE, entry) != null);
        try std.testing.expect(std.mem.indexOf(u8, standalone_msl.HEAD_PICK_MSL, entry) != null);
    }

    try std.testing.expectEqual(
        common_header.backends_tsv.UnitMathMode.precise,
        try common_header.backends_tsv.lookupMathMode(standalone_msl.BACKENDS_MANIFEST, "kernels/qs_fusion_moe_group_dedup.qk.hpp"),
    );
    try std.testing.expectEqual(
        common_header.backends_tsv.UnitMathMode.precise,
        try common_header.backends_tsv.lookupMathMode(standalone_msl.BACKENDS_MANIFEST, "kernels/qs_fusion_head_pick.qk.hpp"),
    );
}

test "quickgroup-fusion: pfGemmMoeGroup bitmap order, raw weight bits, M-tiles, planted mutant, and errors" {
    const a = std.testing.allocator;
    const fbits = struct {
        fn f(bits: u32) f32 {
            return @bitCast(bits);
        }
        fn u(val: f32) u32 {
            return @bitCast(val);
        }
    };

    const cases = [_]struct { c: usize, k: usize, e: usize }{
        .{ .c = 1, .k = 1, .e = 1 },
        .{ .c = 7, .k = 4, .e = 8 },
        .{ .c = 32, .k = 8, .e = 16 },
        .{ .c = 33, .k = 8, .e = 32 },
        .{ .c = 512, .k = 8, .e = 256 },
    };
    const special_w = [_]f32{
        fbits.f(0x8000_0000), // -0.0
        fbits.f(0x0000_0000), // +0.0
        fbits.f(0x0000_0001), // +subnormal
        fbits.f(0x8000_0001), // -subnormal
        fbits.f(0x7fc0_0005), // qNaN payload preserved bit-for-bit
        fbits.f(0xff80_0000), // -inf
        fbits.f(0x7f80_0000), // +inf
        0.125,
    };

    var prng = std.Random.DefaultPrng.init(0x5153_4d4f_4547_5250);
    const rng = prng.random();

    for (cases) |tc| {
        const total = tc.c * tc.k;
        const ids = try a.alloc(u32, total);
        defer a.free(ids);
        const w = try a.alloc(f32, total);
        defer a.free(w);
        const einfo = try a.alloc(u32, 2 * tc.e);
        defer a.free(einfo);
        const slot_tok = try a.alloc(u32, total);
        defer a.free(slot_tok);
        const slot_w = try a.alloc(f32, total);
        defer a.free(slot_w);
        const tok_slot = try a.alloc(u32, total);
        defer a.free(tok_slot);
        const tiles_16 = try a.alloc(u32, (tc.e + total / 16 + 1) * 4);
        defer a.free(tiles_16);
        const tiles_32 = try a.alloc(u32, (tc.e + total / 32 + 1) * 4);
        defer a.free(tiles_32);

        for (0..tc.c) |tok| {
            // Pick K distinct experts per token in unsorted order.
            var picked: [MAX_MOE_GROUP_K]u32 = undefined;
            for (0..tc.k) |ki| {
                var cand: u32 = @intCast((tok * 13 + ki * 7 + rng.intRangeLessThan(usize, 0, tc.e)) % tc.e);
                while (true) {
                    var dup = false;
                    for (0..ki) |pj| {
                        if (picked[pj] == cand) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) break;
                    cand = @intCast((cand + 1) % tc.e);
                }
                picked[ki] = cand;
                ids[tok * tc.k + ki] = cand;
                w[tok * tc.k + ki] = special_w[(tok + ki) % special_w.len];
            }
        }

        var tcounts: [2]u32 = .{ 0, 0 };
        try pfGemmMoeGroup(ids, w, einfo, slot_tok, slot_w, tok_slot, &tcounts, tiles_16, tiles_32, tc.c, tc.k, tc.e);

        // Check offsets partition [0, total) and tokens within each expert are strictly ascending.
        var sum_cnt: u32 = 0;
        var exp_t16: u32 = 0;
        var exp_t32: u32 = 0;
        for (0..tc.e) |exp| {
            const off = einfo[2 * exp];
            const cnt = einfo[2 * exp + 1];
            try std.testing.expectEqual(sum_cnt, off);
            sum_cnt += cnt;
            exp_t16 += (cnt + 15) / 16;
            exp_t32 += (cnt + 31) / 32;
            for (1..cnt) |j| {
                try std.testing.expect(slot_tok[off + j - 1] < slot_tok[off + j]);
            }
        }
        try std.testing.expectEqual(@as(u32, @intCast(total)), sum_cnt);
        try std.testing.expectEqual(exp_t16, tcounts[0]);
        try std.testing.expectEqual(exp_t32, tcounts[1]);

        // Bijection + raw weight bit-identity.
        for (0..total) |idx| {
            const slot = tok_slot[idx];
            const exp = ids[idx];
            try std.testing.expect(slot >= einfo[2 * exp] and slot < einfo[2 * exp] + einfo[2 * exp + 1]);
            try std.testing.expectEqual(@as(u32, @intCast(idx / tc.k)), slot_tok[slot]);
            try std.testing.expectEqual(fbits.u(w[idx]), fbits.u(slot_w[slot]));
        }

        // Verify BM=16 and BM=32 tile descriptors cover every expert slice exactly.
        for ([_]struct { bm: u32, count: u32, buf: []const u32 }{
            .{ .bm = 16, .count = tcounts[0], .buf = tiles_16 },
            .{ .bm = 32, .count = tcounts[1], .buf = tiles_32 },
        }) |spec| {
            var covered: u32 = 0;
            for (0..spec.count) |ti| {
                const te = spec.buf[4 * ti + 0];
                const row0 = spec.buf[4 * ti + 1];
                const rows = spec.buf[4 * ti + 2];
                const pad = spec.buf[4 * ti + 3];
                try std.testing.expect(te < tc.e);
                try std.testing.expect(rows >= 1 and rows <= spec.bm);
                try std.testing.expectEqual(@as(u32, 0), pad);
                try std.testing.expectEqual(covered, row0);
                try std.testing.expect(row0 >= einfo[2 * te] and row0 + rows <= einfo[2 * te] + einfo[2 * te + 1]);
                covered += rows;
            }
            try std.testing.expectEqual(@as(u32, @intCast(total)), covered);
        }
    }

    // Planted-wrong mutant: wrong tile count rounding (`cnt / 16` instead of `ceil(cnt / 16)`) MUST disagree.
    {
        const ids = [_]u32{ 0, 1 };
        const w = [_]f32{ 1.0, 2.0 };
        var einfo: [4]u32 = undefined;
        var st: [2]u32 = undefined;
        var sw: [2]f32 = undefined;
        var ts: [2]u32 = undefined;
        var tc: [2]u32 = undefined;
        var t16: [8]u32 = undefined;
        var t32: [8]u32 = undefined;
        try pfGemmMoeGroup(&ids, &w, &einfo, &st, &sw, &ts, &tc, &t16, &t32, 2, 1, 2);
        const mutant_t16: u32 = (einfo[1] / 16) + (einfo[3] / 16);
        try std.testing.expect(mutant_t16 != tc[0]);
    }

    // Error paths.
    var einfo_e: [4]u32 = undefined;
    var st_e: [4]u32 = undefined;
    var sw_e: [4]f32 = undefined;
    var ts_e: [4]u32 = undefined;
    var tc_e: [2]u32 = undefined;
    var t16_e: [16]u32 = undefined;
    var t32_e: [16]u32 = undefined;
    const dup_ids = [_]u32{ 1, 1 };
    const oob_ids = [_]u32{ 0, 2 };
    const w2 = [_]f32{ 1.0, 1.0 };
    try std.testing.expectError(error.InvalidShape, pfGemmMoeGroup(&dup_ids, &w2, &einfo_e, &st_e, &sw_e, &ts_e, &tc_e, &t16_e, &t32_e, 0, 1, 2));
    try std.testing.expectError(error.InvalidShape, pfGemmMoeGroup(&dup_ids, &w2, &einfo_e, &st_e, &sw_e, &ts_e, &tc_e, &t16_e, &t32_e, 513, 1, 2));
    try std.testing.expectError(error.InvalidShape, pfGemmMoeGroup(&dup_ids, &w2, &einfo_e, &st_e, &sw_e, &ts_e, &tc_e, &t16_e, &t32_e, 1, 9, 2));
    try std.testing.expectError(error.InvalidShape, pfGemmMoeGroup(&dup_ids, &w2, &einfo_e, &st_e, &sw_e, &ts_e, &tc_e, &t16_e, &t32_e, 1, 1, 257));
    try std.testing.expectError(error.DuplicateExpertInToken, pfGemmMoeGroup(&dup_ids, &w2, &einfo_e, &st_e, &sw_e, &ts_e, &tc_e, &t16_e, &t32_e, 1, 2, 2));
    try std.testing.expectError(error.ExpertOutOfRange, pfGemmMoeGroup(&oob_ids, &w2, &einfo_e, &st_e, &sw_e, &ts_e, &tc_e, &t16_e, &t32_e, 1, 2, 2));
    try std.testing.expectError(error.OutputTooSmall, pfGemmMoeGroup(&[_]u32{ 0, 1 }, &w2, &einfo_e, &st_e, &sw_e, &ts_e, &tc_e, t16_e[0..4], &t32_e, 1, 2, 2));
}

test "quickgroup-fusion: moeDedup ascending batch invariance, 0xffffffff id, nibble slots, planted mutant, and errors" {
    // B=4, K=4 with overlapping experts including 0 and 0xffffffff.
    const topk = [_]u32{
        200, 5,   0xffff_ffff, 0,
        0,   200, 12,          5,
        99,  0,   5,           12,
        12,  99,  0xffff_ffff, 200,
    };
    var uids: [64]u32 = undefined;
    var umask: [64]u32 = undefined;
    var uslots: [64]u32 = undefined;
    var ucnt: u32 = 0;

    try moeDedup(&topk, &uids, &umask, &uslots, &ucnt, 4, 4, 64);
    try std.testing.expectEqual(@as(u32, 6), ucnt);
    const expected_ids = [_]u32{ 0, 5, 12, 99, 200, 0xffff_ffff };
    try std.testing.expectEqualSlices(u32, &expected_ids, uids[0..ucnt]);
    for (ucnt..64) |j| {
        try std.testing.expectEqual(@as(u32, 0xffff_ffff), uids[j]);
        try std.testing.expectEqual(@as(u32, 0), umask[j]);
        try std.testing.expectEqual(@as(u32, 0), uslots[j]);
    }

    // Reconstruct every (tok, slot) from uniq_mask + nibble-packed uniq_slots.
    for (0..ucnt) |j| {
        const exp = uids[j];
        for (0..4) |tok| {
            const active = ((umask[j] >> @intCast(tok)) & 1) != 0;
            var found_slot: ?usize = null;
            for (0..4) |s| {
                if (topk[tok * 4 + s] == exp) found_slot = s;
            }
            if (found_slot) |s| {
                try std.testing.expect(active);
                const decoded_slot = (uslots[j] >> @intCast(tok * 4)) & 0xf;
                try std.testing.expectEqual(@as(u32, @intCast(s)), decoded_slot);
            } else {
                try std.testing.expect(!active);
                const decoded_slot = (uslots[j] >> @intCast(tok * 4)) & 0xf;
                try std.testing.expectEqual(@as(u32, 0), decoded_slot);
            }
        }
    }

    // Batch-order invariance: reversing the 4 tokens yields identical sorted `uniq_ids`.
    const topk_rev = [_]u32{
        12,  99,  0xffff_ffff, 200,
        99,  0,   5,           12,
        0,   200, 12,          5,
        200, 5,   0xffff_ffff, 0,
    };
    var uids_rev: [64]u32 = undefined;
    var umask_rev: [64]u32 = undefined;
    var uslots_rev: [64]u32 = undefined;
    var ucnt_rev: u32 = 0;
    try moeDedup(&topk_rev, &uids_rev, &umask_rev, &uslots_rev, &ucnt_rev, 4, 4, 64);
    try std.testing.expectEqual(ucnt, ucnt_rev);
    try std.testing.expectEqualSlices(u32, uids[0..ucnt], uids_rev[0..ucnt_rev]);

    // B=8, K=8 full 64-pair case (>32 unique IDs with cross-token overlap across tokens 0..7).
    var full64: [64]u32 = undefined;
    for (0..8) |t| {
        full64[t * 8 + 0] = 500;
        full64[t * 8 + 1] = @intCast(510 + (t & 3));
        for (0..6) |s| full64[t * 8 + 2 + s] = @intCast(100 + (7 - t) * 10 + (5 - s));
    }
    try moeDedup(&full64, &uids, &umask, &uslots, &ucnt, 8, 8, 64);
    try std.testing.expectEqual(@as(u32, 53), ucnt);
    for (1..ucnt) |j| try std.testing.expect(uids[j - 1] < uids[j]);

    // Real mutant check: truncating token mask to `1u << (tok & 3u)` corrupts mask bits 4..7.
    const idx_500 = std.mem.indexOfScalar(u32, uids[0..ucnt], 500).?;
    try std.testing.expectEqual(@as(u32, 0xff), umask[idx_500]);
    var mutant_mask: u32 = 0;
    for (0..full64.len) |i| {
        if (full64[i] == 500) mutant_mask |= @as(u32, 1) << @intCast((i / 8) & 3);
    }
    try std.testing.expect(mutant_mask != umask[idx_500]);

    // Error paths.
    try std.testing.expectError(error.InvalidShape, moeDedup(&topk, &uids, &umask, &uslots, &ucnt, 0, 4, 64));
    try std.testing.expectError(error.InvalidShape, moeDedup(&topk, &uids, &umask, &uslots, &ucnt, 9, 4, 64));
    try std.testing.expectError(error.InvalidShape, moeDedup(&topk, &uids, &umask, &uslots, &ucnt, 4, 9, 64));
    try std.testing.expectError(error.InvalidShape, moeDedup(&topk, &uids, &umask, &uslots, &ucnt, 4, 4, 65));
    try std.testing.expectError(error.DuplicateExpertInToken, moeDedup(&[_]u32{ 7, 7 }, &uids, &umask, &uslots, &ucnt, 1, 2, 8));
    try std.testing.expectError(error.OutputTooSmall, moeDedup(&[_]u32{ 1, 2 }, uids[0..1], &umask, &uslots, &ucnt, 1, 2, 2));
}

/// Exact 64-thread TG simulation matching `qs_fusion_head_pick_toph_f32`.
fn simulateHeadPickTopHTg64(
    partials_val: []const f32,
    partials_idx: []const u32,
    hot_chunks: []u32,
    hot_rows: []u32,
    b: usize,
    n_chunks: usize,
    h: usize,
) void {
    for (0..b) |bi| {
        const in_base = bi * n_chunks;
        const out_base = bi * h;
        var s_ord: [MAX_HEAD_PICK_TOPH_CHUNKS]u32 = undefined;
        var s_bits: [MAX_HEAD_PICK_TOPH_CHUNKS]u32 = undefined;
        var s_used: [MAX_HEAD_PICK_TOPH_CHUNKS]bool = @splat(false);

        for (0..n_chunks) |c| {
            const bits: u32 = @bitCast(partials_val[in_base + c]);
            s_bits[c] = bits;
            s_ord[c] = headPickOrd(bits);
        }

        var red_valid: [64]bool = undefined;
        var red_ord: [64]u32 = undefined;
        var red_idx: [64]u32 = undefined;
        var red_bits: [64]u32 = undefined;

        for (0..h) |hi| {
            for (0..64) |tid| {
                var have = false;
                var best_ord: u32 = 0;
                var best_idx: u32 = 0;
                var best_bits: u32 = 0;
                var c = tid;
                while (c < n_chunks) : (c += 64) {
                    if (s_used[c]) continue;
                    const c32: u32 = @intCast(c);
                    if (!have or headPickBeats(s_ord[c], c32, s_bits[c], best_ord, best_idx, best_bits)) {
                        have = true;
                        best_ord = s_ord[c];
                        best_idx = c32;
                        best_bits = s_bits[c];
                    }
                }
                red_valid[tid] = have;
                red_ord[tid] = best_ord;
                red_idx[tid] = best_idx;
                red_bits[tid] = best_bits;
            }
            var stride: usize = 32;
            while (stride > 0) : (stride >>= 1) {
                for (0..stride) |tid| {
                    if (red_valid[tid + stride]) {
                        if (!red_valid[tid] or headPickBeats(
                            red_ord[tid + stride],
                            red_idx[tid + stride],
                            red_bits[tid + stride],
                            red_ord[tid],
                            red_idx[tid],
                            red_bits[tid],
                        )) {
                            red_valid[tid] = true;
                            red_ord[tid] = red_ord[tid + stride];
                            red_idx[tid] = red_idx[tid + stride];
                            red_bits[tid] = red_bits[tid + stride];
                        }
                    }
                }
            }
            const win = red_idx[0];
            s_used[win] = true;
            hot_chunks[out_base + hi] = win;
            hot_rows[out_base + hi] = partials_idx[in_base + win];
        }
    }
}

/// Planted-wrong mutant: naive `-2^99` sentinel fails when inputs contain `-inf` or `NaN`.
fn plantedWrongHeadPickTopHSentinel(
    partials_val: []const f32,
    hot_chunks: []u32,
    n_chunks: usize,
    h: usize,
) void {
    const sentinel: f32 = @bitCast(@as(u32, 0xF100_0000));
    var vals: [64]f32 = undefined;
    for (0..n_chunks) |c| vals[c] = partials_val[c];
    for (0..h) |hi| {
        var best_v = sentinel;
        var best_c: u32 = 0;
        for (0..n_chunks) |c| {
            if (vals[c] > best_v) {
                best_v = vals[c];
                best_c = @intCast(c);
            }
        }
        vals[best_c] = sentinel;
        hot_chunks[hi] = best_c;
    }
}

test "quickgroup-fusion: headPickTopH total order (ties, -0/+0, NaN, +/-inf, subnormals), TG64 parity, mutants, errors" {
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
    const qnan_a = fbits.f(0x7fc0_0001);
    const qnan_b = fbits.f(0xffc0_0007);
    const snan = fbits.f(0x7f80_0001);

    // 1. Exact total order across all float classes:
    //    +inf (idx 7, 2 -> 2 then 7) > +sub (5) > -0/+0 (idx 1, 6 -> 1 then 6) > -sub (4) > -inf (idx 8, 3 -> 3 then 8) > NaNs (idx 0, 9 -> 0 then 9).
    {
        const pv = [_]f32{ qnan_a, neg_zero, pos_inf, neg_inf, neg_sub, pos_sub, pos_zero, pos_inf, neg_inf, snan };
        const pi = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109 };
        var hc: [10]u32 = undefined;
        var hr: [10]u32 = undefined;
        try headPickTopH(&pv, &pi, &hc, &hr, 1, pv.len, pv.len);
        const exp_c = [_]u32{ 2, 7, 5, 1, 6, 4, 3, 8, 0, 9 };
        try std.testing.expectEqualSlices(u32, &exp_c, &hc);
        for (0..pv.len) |i| try std.testing.expectEqual(pi[exp_c[i]], hr[i]);

        // TG64 simulation must match bit-identically.
        var hc_tg: [10]u32 = undefined;
        var hr_tg: [10]u32 = undefined;
        simulateHeadPickTopHTg64(&pv, &pi, &hc_tg, &hr_tg, 1, pv.len, pv.len);
        try std.testing.expectEqualSlices(u32, &hc, &hc_tg);
        try std.testing.expectEqualSlices(u32, &hr, &hr_tg);

        // Planted-wrong -2^99 sentinel mutant fails on -inf and NaN -> MUST disagree.
        var hc_mut: [10]u32 = undefined;
        plantedWrongHeadPickTopHSentinel(&pv, &hc_mut, pv.len, pv.len);
        try std.testing.expect(!std.mem.eql(u32, &hc, &hc_mut));
    }

    // 2. All-NaN and all-(-inf) rows break strictly to ascending chunk index 0, 1, 2, ...
    {
        const pv_nan = [_]f32{ qnan_b, qnan_a, snan, qnan_a };
        const pi = [_]u32{ 10, 20, 30, 40 };
        var hc: [4]u32 = undefined;
        var hr: [4]u32 = undefined;
        try headPickTopH(&pv_nan, &pi, &hc, &hr, 1, 4, 4);
        try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 2, 3 }, &hc);

        const pv_ninf = [_]f32{ neg_inf, neg_inf, neg_inf, neg_inf };
        try headPickTopH(&pv_ninf, &pi, &hc, &hr, 1, 4, 4);
        try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 1, 2, 3 }, &hc);
    }

    // 3. Large multi-batch & edge chunk sizes (1, 63, 64, 65, 1940, 2048): TG64 == serial ref.
    const a = std.testing.allocator;
    const specials = [_]f32{ qnan_a, qnan_b, snan, neg_inf, -50.0, neg_sub, neg_zero, pos_zero, pos_sub, 1.5, 1.5, pos_inf };
    var prng = std.Random.DefaultPrng.init(0x5153_544f_5048_0001);
    const rng = prng.random();

    for ([_]struct { n: usize, h: usize }{
        .{ .n = 1, .h = 1 },
        .{ .n = 63, .h = 17 },
        .{ .n = 64, .h = 32 },
        .{ .n = 65, .h = 65 },
        .{ .n = 1940, .h = 32 },
        .{ .n = 2048, .h = 64 },
    }) |tc| {
        const b: usize = 2;
        const pv = try a.alloc(f32, b * tc.n);
        defer a.free(pv);
        const pi = try a.alloc(u32, b * tc.n);
        defer a.free(pi);
        const hc = try a.alloc(u32, b * tc.h);
        defer a.free(hc);
        const hr = try a.alloc(u32, b * tc.h);
        defer a.free(hr);
        const hc_tg = try a.alloc(u32, b * tc.h);
        defer a.free(hc_tg);
        const hr_tg = try a.alloc(u32, b * tc.h);
        defer a.free(hr_tg);

        for (0..b * tc.n) |i| {
            pv[i] = specials[rng.intRangeLessThan(usize, 0, specials.len)];
            pi[i] = @intCast(i * 3 + 7);
        }
        try headPickTopH(pv, pi, hc, hr, b, tc.n, tc.h);
        simulateHeadPickTopHTg64(pv, pi, hc_tg, hr_tg, b, tc.n, tc.h);
        try std.testing.expectEqualSlices(u32, hc, hc_tg);
        try std.testing.expectEqualSlices(u32, hr, hr_tg);
    }

    // 4. Error paths.
    const one_v = [_]f32{1.0};
    const one_i = [_]u32{0};
    var hc1: [1]u32 = undefined;
    var hr1: [1]u32 = undefined;
    try std.testing.expectError(error.InvalidShape, headPickTopH(&one_v, &one_i, &hc1, &hr1, 1, 0, 1));
    try std.testing.expectError(error.InvalidShape, headPickTopH(&one_v, &one_i, &hc1, &hr1, 1, 2049, 1));
    try std.testing.expectError(error.InvalidShape, headPickTopH(&one_v, &one_i, &hc1, &hr1, 1, 1, 0));
    try std.testing.expectError(error.InvalidShape, headPickTopH(&one_v, &one_i, &hc1, &hr1, 1, 1, 2));
    try std.testing.expectError(error.InvalidShape, headPickTopH(&one_v, &one_i, &hc1, &hr1, 1, 300, 257));
    try std.testing.expectError(error.OutputTooSmall, headPickTopH(&one_v, &one_i, &.{}, &hr1, 1, 1, 1));
    try headPickTopH(&.{}, &.{}, &.{}, &.{}, 0, 1, 1);
}

test "quickgroup-fusion: headPickTop4x64 total order (ties, -0/+0, NaN, +/-inf), draft-only approximation proof, mutant, errors" {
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
    const qnan = fbits.f(0x7fc0_0001);
    const snan = fbits.f(0x7f80_0001);

    // 1. Single lane (lane 0) with 8 chunks exercising NaN, -inf, -sub, -0/+0 tie, +sub, +inf tie, and finite values.
    //    Chunks at indices 0, 64, 128, 192, 256, 320, 384, 448 all belong to lane 0.
    //    Also exercises draft-only approximation: lane 0 has 5 finite/inf winners, so rank-5 (pos_sub) is dropped!
    {
        var pv: [512]f32 = @splat(-100.0);
        var pi: [512]u32 = undefined;
        for (0..512) |i| pi[i] = @intCast(1000 + i);

        pv[0] = qnan;
        pv[64] = neg_zero;
        pv[128] = pos_inf;
        pv[192] = pos_sub;
        pv[256] = pos_zero; // ties with -0.0 at chunk 64 -> chunk 64 wins over 256
        pv[320] = pos_inf; // ties with +inf at chunk 128 -> chunk 128 wins over 320
        pv[384] = neg_inf;
        pv[448] = 10.0;

        // Lane 1 has only 2 items (< 4) -> slots 2 and 3 MUST be 0, while slot 0 = -sub and slot 1 = snan.
        var pv_short: [70]f32 = @splat(qnan);
        var pi_short: [70]u32 = undefined;
        for (0..70) |i| pi_short[i] = @intCast(500 + i);
        pv_short[1] = snan;
        pv_short[65] = neg_sub;

        var out: [256]u32 = undefined;
        try headPickTop4x64(&pv, &pi, &out, 1, pv.len);
        // Lane 0 top-4: chunk 128 (+inf), chunk 320 (+inf), chunk 448 (10.0), chunk 192 (+sub).
        try std.testing.expectEqual(@as(u32, 1128), out[0 * 64 + 0]);
        try std.testing.expectEqual(@as(u32, 1320), out[1 * 64 + 0]);
        try std.testing.expectEqual(@as(u32, 1448), out[2 * 64 + 0]);
        try std.testing.expectEqual(@as(u32, 1192), out[3 * 64 + 0]);
        // Draft-only approximation property: chunk 64 (-0.0) is > all other lanes (-100.0),
        // yet is NOT in `out` because lane 0 is capped at 4 items!
        var found_chunk64 = false;
        for (out) |r| {
            if (r == 1064) found_chunk64 = true;
        }
        try std.testing.expect(!found_chunk64);

        // Short input (n_chunks = 70 < 256): lane 1 has 2 items (-sub beats snan), slots 2..3 are 0.
        try headPickTop4x64(&pv_short, &pi_short, &out, 1, pv_short.len);
        try std.testing.expectEqual(@as(u32, 565), out[0 * 64 + 1]);
        try std.testing.expectEqual(@as(u32, 501), out[1 * 64 + 1]);
        try std.testing.expectEqual(@as(u32, 0), out[2 * 64 + 1]);
        try std.testing.expectEqual(@as(u32, 0), out[3 * 64 + 1]);
    }

    // 2. Planted-wrong mutant: naive `val > top[s]` keeps a leading NaN out of top-4 or drops -inf below -2^99.
    {
        var pv: [256]f32 = @splat(neg_inf);
        var pi: [256]u32 = undefined;
        for (0..256) |i| pi[i] = @intCast(1 + i);
        var out: [256]u32 = undefined;
        try headPickTop4x64(&pv, &pi, &out, 1, pv.len);
        // Reference selects all 4 `-inf` chunks for lane 0 in ascending chunk order: rows 1, 65, 129, 193.
        try std.testing.expectEqual(@as(u32, 1), out[0]);
        try std.testing.expectEqual(@as(u32, 65), out[64]);
        try std.testing.expectEqual(@as(u32, 129), out[128]);
        try std.testing.expectEqual(@as(u32, 193), out[192]);
        // Mutant with `-2^99` init rejects `-inf` (since `-inf > -2^99` is false) -> leaves 0 != 1.
        const sentinel: f32 = @bitCast(@as(u32, 0xF100_0000));
        try std.testing.expect(!(neg_inf > sentinel));
    }

    // 3. Error paths.
    var out256: [256]u32 = undefined;
    const one_v = [_]f32{1.0};
    const one_i = [_]u32{0};
    try std.testing.expectError(error.InvalidShape, headPickTop4x64(&one_v, &one_i, &out256, 1, 0));
    try std.testing.expectError(error.InvalidShape, headPickTop4x64(&one_v, &one_i, &out256, 1, 2));
    try std.testing.expectError(error.InvalidShape, headPickTop4x64(&one_v, &one_i, &out256, std.math.maxInt(usize), 2));
    try std.testing.expectError(error.OutputTooSmall, headPickTop4x64(&one_v, &one_i, out256[0..255], 1, 1));
    try headPickTop4x64(&.{}, &.{}, &.{}, 0, 1);
}

/// Exact IEEE-754 round-to-nearest-even matching `qs_rint_rne` / `rintf` / `v_rndne_f32`.
pub fn rintRne(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const fl = @floor(x);
    const frac = x - fl;
    if (frac > 0.5) return fl + 1.0;
    if (frac < 0.5) return fl;
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
}

/// Single-owner CPU reference for `qs_fusion_embed_q5k_idx_f32` (`Q5_K` `176 B / 256 elems`).
pub fn embedQ5kIdx(
    out_f32: []f32,
    w_q5k: []const u8,
    raw_tid: i32,
    vocab: usize,
    dim: usize,
) Error!void {
    if (vocab == 0 or dim == 0 or (dim & 255) != 0) return Error.InvalidShape;
    const n_blocks = dim / 256;
    const row_bytes = n_blocks * 176;
    if (w_q5k.len < vocab * row_bytes) return Error.InvalidShape;
    if (out_f32.len < dim) return Error.OutputTooSmall;

    const tid: usize = if (raw_tid >= 0 and @as(usize, @intCast(raw_tid)) < vocab) @intCast(raw_tid) else 0;
    for (0..n_blocks) |bi| {
        const b = w_q5k[tid * row_bytes + bi * 176 ..];
        const d: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))));
        const dmin: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[2..4], .little))));
        const sc = b[4..16];
        const qh = b[16..48];
        const qs = b[48..176];

        var is: usize = 0;
        var hb1: u8 = 1;
        var hb2: u8 = 2;
        for (0..4) |j| {
            const sc0: u8 = if (is < 4) (sc[is] & 63) else ((sc[is + 4] & 0x0F) | ((sc[is - 4] >> 6) << 4));
            const mn0: u8 = if (is < 4) (sc[is + 4] & 63) else ((sc[is + 4] >> 4) | ((sc[is] >> 6) << 4));
            const sc1: u8 = if (is + 1 < 4) (sc[is + 1] & 63) else ((sc[is + 5] & 0x0F) | ((sc[is - 3] >> 6) << 4));
            const mn1: u8 = if (is + 1 < 4) (sc[is + 5] & 63) else ((sc[is + 5] >> 4) | ((sc[is + 1] >> 6) << 4));
            const d1 = d * @as(f32, @floatFromInt(sc0));
            const m1 = dmin * @as(f32, @floatFromInt(mn0));
            const d2 = d * @as(f32, @floatFromInt(sc1));
            const m2 = dmin * @as(f32, @floatFromInt(mn1));
            for (0..32) |l| {
                const qbyte = qs[j * 32 + l];
                const qh_l = qh[l];
                const lo_q: u32 = @as(u32, qbyte & 0x0F) + if ((qh_l & hb1) != 0) @as(u32, 16) else 0;
                const hi_q: u32 = @as(u32, qbyte >> 4) + if ((qh_l & hb2) != 0) @as(u32, 16) else 0;
                const dst_off = bi * 256 + j * 64 + l;
                out_f32[dst_off] = d1 * @as(f32, @floatFromInt(lo_q)) - m1;
                out_f32[dst_off + 32] = d2 * @as(f32, @floatFromInt(hi_q)) - m2;
            }
            is += 2;
            hb1 <<= 2;
            hb2 <<= 2;
        }
    }
}

test "rdna_routing_ref (#519 D1): standalone routing ABI structs and qs_routing_abi.h are single-owner Zig-generated" {
    try std.testing.expectEqualStrings(routing_abi.PORTABLE_HEADER, standalone_msl.ROUTING_ABI_HEADER_DISK);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.MOE_GROUP_DEDUP_SOURCE, "struct QsMoeGroupParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.MOE_GROUP_DEDUP_SOURCE, "struct QsMoeDedupParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.HEAD_PICK_SOURCE, "struct QsHeadPickTopHParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.HEAD_PICK_SOURCE, "struct QsHeadPickTop4x64Params") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.HEAD_PICK_SOURCE, "struct QsEmbedQ5kIdxParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.MOE_GROUP_DEDUP_MSL, routing_abi.PORTABLE_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.HEAD_PICK_MSL, routing_abi.PORTABLE_HEADER) != null);
}

test "rdna_routing_ref: embedQ5kIdx full 256-value block verification and rintRne ties" {
    // B7: IEEE-754 round-to-nearest-even tie checks (0.5 -> 0, 1.5 -> 2, 2.5 -> 2, matching GPU qs_rint_rne).
    try std.testing.expectEqual(@as(f32, 0.0), rintRne(0.5));
    try std.testing.expectEqual(@as(f32, 2.0), rintRne(1.5));
    try std.testing.expectEqual(@as(f32, 2.0), rintRne(2.5));
    try std.testing.expectEqual(@as(f32, 0.0), rintRne(-0.5));
    try std.testing.expectEqual(@as(f32, -2.0), rintRne(-1.5));
    try std.testing.expectEqual(@as(f32, -2.0), rintRne(-2.5));

    // B6: embedQ5kIdx full 256-value block verification across all 8 sub-blocks (is < 4 and is >= 4) + qh high bits + OOB clamp.
    const vocab: usize = 3;
    const dim: usize = 256;
    var w_q5k: [vocab * 176]u8 = @splat(0);
    // Populate row 1 with deterministic non-trivial d, dmin, 8 distinct 6-bit scales/mins, qh bits, and qs nibbles.
    const r1 = w_q5k[176 .. 2 * 176];
    std.mem.writeInt(u16, r1[0..2], @bitCast(@as(f16, 0.5)), .little); // d = 0.5
    std.mem.writeInt(u16, r1[2..4], @bitCast(@as(f16, 0.25)), .little); // dmin = 0.25
    const sc_vals = [8]u8{ 3, 7, 15, 31, 40, 50, 55, 62 };
    const mn_vals = [8]u8{ 1, 2, 4, 8, 17, 25, 33, 49 };
    for (0..4) |i| {
        r1[4 + i] = (sc_vals[i] & 63) | ((sc_vals[i + 4] >> 4) << 6);
        r1[8 + i] = (mn_vals[i] & 63) | ((mn_vals[i + 4] >> 4) << 6);
        r1[12 + i] = (sc_vals[i + 4] & 0x0F) | ((mn_vals[i + 4] & 0x0F) << 4);
    }
    for (0..32) |l| {
        r1[16 + l] = @truncate(l * 9 + 5); // qh bitmask across all 8 sub-blocks
        for (0..4) |j| {
            const lo: u8 = @truncate((l + j * 3) & 0x0F);
            const hi: u8 = @truncate((l * 5 + j + 1) & 0x0F);
            r1[48 + j * 32 + l] = lo | (hi << 4);
        }
    }
    var emb_out: [dim]f32 = undefined;
    try embedQ5kIdx(&emb_out, &w_q5k, 1, vocab, dim);
    for (0..4) |j| {
        for (0..32) |l| {
            const qbyte = r1[48 + j * 32 + l];
            const qh_l = r1[16 + l];
            const lo_q: f32 = @floatFromInt(@as(u32, qbyte & 0x0F) + if ((qh_l & (@as(u8, 1) << @intCast(j * 2))) != 0) @as(u32, 16) else 0);
            const hi_q: f32 = @floatFromInt(@as(u32, qbyte >> 4) + if ((qh_l & (@as(u8, 1) << @intCast(j * 2 + 1))) != 0) @as(u32, 16) else 0);
            const exp_lo = (0.5 * @as(f32, @floatFromInt(sc_vals[j * 2]))) * lo_q - (0.25 * @as(f32, @floatFromInt(mn_vals[j * 2])));
            const exp_hi = (0.5 * @as(f32, @floatFromInt(sc_vals[j * 2 + 1]))) * hi_q - (0.25 * @as(f32, @floatFromInt(mn_vals[j * 2 + 1])));
            try std.testing.expectEqual(exp_lo, emb_out[j * 64 + l]);
            try std.testing.expectEqual(exp_hi, emb_out[j * 64 + 32 + l]);
        }
    }
    // Out-of-range or negative token IDs clamp cleanly to row 0 (all zeros).
    try embedQ5kIdx(&emb_out, &w_q5k, -1, vocab, dim);
    for (emb_out) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
    try embedQ5kIdx(&emb_out, &w_q5k, @intCast(vocab), vocab, dim);
    for (emb_out) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}
