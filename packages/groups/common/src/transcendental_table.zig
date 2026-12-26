// SPDX-License-Identifier: Apache-2.0
//! Single-owner exact binary lookup table format (`QST1`) for unary `f32 -> f32` GPU
//! transcendentals (`v_rcp_f32`, `v_rsq_f32`, `v_exp_f32`, `v_log_f32`) on AMD RDNA (#207).
//!
//! Design goals:
//!   - 100% lossless bit-exact reconstruction across all `2^32` `u32` inputs (or `2^domain_bits`
//!     in fast unit tests), with ZERO unverified compression assumptions.
//!   - Every table records `full_sha256` (ground-truth SHA-256 of the raw little-endian `u32`
//!     GPU output stream across the full domain) and `hsaco_sha256` (pinned LLVM 19 HSACO).
//!   - Before serialization, `selfVerify()` checks internal consistency by reconstructing every
//!     output via `lookup()` and asserting `reconstructed_sha256 == full_sha256`. Any single-bit
//!     compression or lookup error fails closed.
//!   - Table files are stored outside the public repository; external trust anchors are the
//!     caller-supplied file SHA-256 verified by `deserializeVerified` and the second-box
//!     `--verify-sha256` check against `full_sha256`.

const std = @import("std");

pub const MAGIC = [4]u8{ 'Q', 'S', 'T', '1' };
pub const TABLE_SCHEMA_REV: u32 = 1;
pub const HEADER_BYTES: usize = 104;

pub const MANTISSA_COUNT: usize = 1 << 23; // 8,388,608
pub const EXP_SMALL_MIN_E: u32 = 103;
pub const EXP_SMALL_MAX_E: u32 = 126;
pub const EXP_SMALL_EXP_COUNT: usize = EXP_SMALL_MAX_E - EXP_SMALL_MIN_E + 1; // 24
/// 2 signs x 24 exponents x 2^23 mantissas = 402,653,184 inputs -> 2 bits each = 100,663,296 B.
pub const EXP_SMALL_DELTA_BYTES: usize = (2 * EXP_SMALL_EXP_COUNT * MANTISSA_COUNT) / 4;

pub const CANONICAL_QNAN_BITS: u32 = 0x7FC0_0000;
pub const NEG_QNAN_BITS: u32 = 0xFFC0_0000;
pub const POS_INF_BITS: u32 = 0x7F80_0000;
pub const NEG_INF_BITS: u32 = 0xFF80_0000;
pub const POS_ONE_BITS: u32 = 0x3F80_0000;

/// Exact IEEE-754 sum `k + f32(base_bits)` rounded toward `-Inf` (floor / RD) to `f32`.
/// Matches RDNA `v_log_f32_e32`'s internal exponent-plus-mantissa addition (`k + log2(1.m)`),
/// which truncates magnitude for `k > 0` and rounds toward `-Inf` for `k < 0`
/// (`fe in [103..134]` for all normal `k != 0`, `base in [0, 1)`).
pub fn logAddFloorF32(k: i32, base_bits: u32) u32 {
    if (k == 0) return base_bits;
    const base_f: f32 = @bitCast(base_bits);
    const sum_d: f64 = @as(f64, @floatFromInt(k)) + @as(f64, @floatCast(base_f));
    if (sum_d == 0.0) return 0x0000_0000;
    const d_bits: u64 = @bitCast(sum_d);
    const sign: u32 = @intCast(d_bits >> 63);
    const de: i32 = @as(i32, @intCast((d_bits >> 52) & 0x7FF)) - 1023;
    const fe: i32 = de + 127;
    if (fe <= 0) return sign << 31;
    if (fe >= 255) return (sign << 31) | POS_INF_BITS;
    const frac_mask: u64 = (@as(u64, 1) << 29) - 1;
    const rem: u64 = d_bits & frac_mask;
    const fm: u32 = @intCast((d_bits & ((@as(u64, 1) << 52) - 1)) >> 29);
    const mag: u32 = (@as(u32, @intCast(fe)) << 23) | fm;
    const out_mag: u32 = if (sign == 1 and rem != 0) mag +% 1 else mag;
    return (sign << 31) | out_mag;
}

pub const UnaryOp = enum(u8) {
    rcp = 0,
    rsq = 1,
    exp = 2,
    log = 3,

    pub fn fromCli(s: []const u8) ?UnaryOp {
        if (std.mem.eql(u8, s, "rcp")) return .rcp;
        if (std.mem.eql(u8, s, "rsq")) return .rsq;
        if (std.mem.eql(u8, s, "exp")) return .exp;
        if (std.mem.eql(u8, s, "log")) return .log;
        return null;
    }

    pub fn cliName(self: UnaryOp) []const u8 {
        return switch (self) {
            .rcp => "rcp",
            .rsq => "rsq",
            .exp => "exp",
            .log => "log",
        };
    }

    pub fn entryName(self: UnaryOp) []const u8 {
        return switch (self) {
            .rcp => "k_sweep_rcp_f32",
            .rsq => "k_sweep_rsq_f32",
            .exp => "k_sweep_exp_f32",
            .log => "k_sweep_log_f32",
        };
    }

    pub fn isaMnemonic(self: UnaryOp) []const u8 {
        return switch (self) {
            .rcp => "v_rcp_f32_e32",
            .rsq => "v_rsq_f32_e32",
            .exp => "v_exp_f32_e32",
            .log => "v_log_f32_e32",
        };
    }

    pub fn baseLutCount(self: UnaryOp) usize {
        return switch (self) {
            .rcp, .exp, .log => MANTISSA_COUNT,
            .rsq => 2 * MANTISSA_COUNT,
        };
    }
};

pub const ChipId = enum(u8) {
    gfx1151 = 1,
    gfx1201 = 2,

    pub fn fromCli(s: []const u8) ?ChipId {
        if (std.mem.eql(u8, s, "gfx1151")) return .gfx1151;
        if (std.mem.eql(u8, s, "gfx1201")) return .gfx1201;
        return null;
    }

    pub fn cliName(self: ChipId) []const u8 {
        return switch (self) {
            .gfx1151 => "gfx1151",
            .gfx1201 => "gfx1201",
        };
    }
};

pub const ConstantRun = struct {
    start: u32,
    len: u32, // >= 1; covers [start, start + len - 1] inclusive
    val: u32,
};

pub const PatchEntry = struct {
    key: u32,
    val: u32,
};

pub const TableError = error{
    InvalidMagic,
    UnsupportedVersion,
    InvalidOp,
    InvalidChip,
    InvalidHeader,
    UnexpectedSize,
    UnsortedOrOverlappingRuns,
    UnsortedOrDuplicatePatches,
    FileSha256Mismatch,
    SelfVerifyMismatch,
    PatchLimitExceeded,
    OutOfMemory,
};

/// Exact index in the `exp` small-delta 2-bit table for `e in [103..126]`.
pub inline fn expSmallDeltaBitIndex(x_u32: u32) ?usize {
    const e = (x_u32 >> 23) & 0xFF;
    if (e < EXP_SMALL_MIN_E or e > EXP_SMALL_MAX_E) return null;
    const sign: usize = @intCast(x_u32 >> 31);
    const e_off: usize = @intCast(e - EXP_SMALL_MIN_E);
    const mant: usize = @intCast(x_u32 & 0x7F_FFFF);
    return ((sign * EXP_SMALL_EXP_COUNT) + e_off) * MANTISSA_COUNT + mant;
}

pub inline fn getTwoBit(buf: []const u8, idx: usize) u2 {
    const byte = buf[idx >> 2];
    const shift: u3 = @intCast((idx & 3) * 2);
    return @truncate(byte >> shift);
}

pub inline fn setTwoBit(buf: []u8, idx: usize, code: u2) void {
    const shift: u3 = @intCast((idx & 3) * 2);
    const mask: u8 = @as(u8, 0x3) << shift;
    buf[idx >> 2] = (buf[idx >> 2] & ~mask) | (@as(u8, code) << shift);
}

/// Canonical IEEE-754 `f64`-rounded `f32` reference for `op(x_u32)` with standard RDNA qNaN.
pub fn ieeeF64Ref(op: UnaryOp, x_u32: u32) u32 {
    const xf: f32 = @bitCast(x_u32);
    if (std.math.isNan(xf)) return CANONICAL_QNAN_BITS;
    const xd: f64 = @floatCast(xf);
    const yd: f64 = switch (op) {
        .rcp => 1.0 / xd,
        .rsq => blk: {
            if (x_u32 == 0x8000_0000) return NEG_INF_BITS;
            if (x_u32 == 0x0000_0000) return POS_INF_BITS;
            if (xd < 0.0) return CANONICAL_QNAN_BITS;
            if (std.math.isPositiveInf(xf)) return 0x0000_0000;
            break :blk 1.0 / @sqrt(xd);
        },
        .exp => blk: {
            if (std.math.isPositiveInf(xf)) return POS_INF_BITS;
            if (std.math.isNegativeInf(xf)) return 0x0000_0000;
            break :blk std.math.exp2(xd);
        },
        .log => blk: {
            if (x_u32 == 0x0000_0000 or x_u32 == 0x8000_0000) return NEG_INF_BITS;
            if (xd < 0.0) return CANONICAL_QNAN_BITS;
            if (std.math.isPositiveInf(xf)) return POS_INF_BITS;
            break :blk std.math.log2(xd);
        },
    };
    const yf: f32 = @floatCast(yd);
    if (std.math.isNan(yf)) return CANONICAL_QNAN_BITS;
    return @bitCast(yf);
}

/// Fast base predictor for `op` given the captured base-exponent `lut` and optional
/// `small_delta` 2-bit array (for `.exp` on `e in 103..126`). Returns `null` only on an
/// explicit escape code `3` in `small_delta` (caller falls through to `patches`).
pub fn predict(
    op: UnaryOp,
    lut: []const u32,
    small_delta: []const u8,
    x_u32: u32,
) ?u32 {
    const sign: u32 = x_u32 >> 31;
    const e: u32 = (x_u32 >> 23) & 0xFF;
    const m: u32 = x_u32 & 0x7F_FFFF;

    switch (op) {
        .rcp => {
            if (lut.len == MANTISSA_COUNT and e >= 2 and e <= 252) {
                const base = lut[m];
                const base_e: i32 = @intCast((base >> 23) & 0xFF);
                const base_m: u32 = base & 0x7F_FFFF;
                const out_e: i32 = base_e + 127 - @as(i32, @intCast(e));
                if (out_e >= 1 and out_e <= 254) {
                    return (sign << 31) | (@as(u32, @intCast(out_e)) << 23) | base_m;
                }
            }
            return ieeeF64Ref(.rcp, x_u32);
        },
        .rsq => {
            if (sign == 1) {
                return if (x_u32 == 0x8000_0000) NEG_INF_BITS else CANONICAL_QNAN_BITS;
            }
            if (lut.len == 2 * MANTISSA_COUNT and e >= 1 and e <= 254) {
                const parity: usize = @intCast(e & 1);
                const base = lut[parity * MANTISSA_COUNT + m];
                const base_e: i32 = @intCast((base >> 23) & 0xFF);
                const base_m: u32 = base & 0x7F_FFFF;
                const ref_e: i32 = 126 + @as(i32, @intCast(parity));
                const out_e: i32 = base_e + @divExact(ref_e - @as(i32, @intCast(e)), 2);
                if (out_e >= 1 and out_e <= 254) {
                    return (@as(u32, @intCast(out_e)) << 23) | base_m;
                }
            }
            return ieeeF64Ref(.rsq, x_u32);
        },
        .exp => {
            if (e == 255) {
                if (m != 0) return CANONICAL_QNAN_BITS;
                return if (sign == 0) POS_INF_BITS else 0x0000_0000;
            }
            if (e < EXP_SMALL_MIN_E) return POS_ONE_BITS;
            if (sign == 0 and x_u32 >= 0x4300_0000) return POS_INF_BITS;
            if (sign == 1 and x_u32 >= 0xC316_0000) return 0x0000_0000;

            if (e <= EXP_SMALL_MAX_E) {
                const ref = ieeeF64Ref(.exp, x_u32);
                if (small_delta.len == EXP_SMALL_DELTA_BYTES) {
                    const idx = expSmallDeltaBitIndex(x_u32).?;
                    return switch (getTwoBit(small_delta, idx)) {
                        0 => ref,
                        1 => ref +% 1,
                        2 => ref -% 1,
                        3 => null,
                    };
                }
                return ref;
            }

            // `1.0 <= |x| < 128` (pos) or `1.0 <= |x| < 150` (neg): use exact `e=127` LUT for
            // normal-output range `x > -126.0` where `x = floor(x) + f_idx * 2^-23`.
            if (lut.len == MANTISSA_COUNT) {
                const xf: f32 = @bitCast(x_u32);
                if (xf > -126.0 and xf < 128.0) {
                    const fl: f32 = @floor(xf);
                    const k: i32 = @intFromFloat(fl);
                    const frac: f32 = xf - fl;
                    const f_idx: u32 = @intFromFloat(@round(frac * 8388608.0));
                    if (f_idx < MANTISSA_COUNT) {
                        const base = lut[f_idx]; // exp2(1 + frac)
                        const base_e: i32 = @intCast((base >> 23) & 0xFF);
                        const base_m: u32 = base & 0x7F_FFFF;
                        const out_e: i32 = base_e + (k - 1);
                        if (out_e >= 1 and out_e <= 254) {
                            return (@as(u32, @intCast(out_e)) << 23) | base_m;
                        }
                    }
                }
            }
            return ieeeF64Ref(.exp, x_u32);
        },
        .log => {
            // Under `.amdhsa_ieee_mode 0`:
            // - NaNs (`e == 255, m != 0`) pass through verbatim.
            // - `+Inf` -> `+Inf`; `-Inf` and negative normals (`sign == 1, e >= 1`) -> `-qNaN (0xFFC00000)`.
            // - `+/-0` -> `-Inf`.
            // - Positive normals (`sign == 0, e in 1..254`): `v_log_f32_e32` computes `k + log2(1.m)`
            //   rounded toward `-Inf` (floor / RD) rather than RNE.
            if (e == 255) {
                if (m != 0) return x_u32;
                return if (sign == 0) POS_INF_BITS else NEG_QNAN_BITS;
            }
            if (x_u32 == 0x0000_0000 or x_u32 == 0x8000_0000) return NEG_INF_BITS;
            if (sign == 1) return if (e == 0) NEG_INF_BITS else NEG_QNAN_BITS;
            if (e == 0) return NEG_INF_BITS;
            if (lut.len == MANTISSA_COUNT) {
                const k: i32 = @as(i32, @intCast(e)) - 127;
                return logAddFloorF32(k, lut[m]);
            }
            return ieeeF64Ref(.log, x_u32);
        },
    }
}

pub const TranscendentalTable = struct {
    op: UnaryOp,
    chip: ChipId,
    domain_bits: u32,
    full_sha256: [32]u8,
    hsaco_sha256: [32]u8,
    lut: []u32,
    small_delta: []u8,
    runs: []ConstantRun,
    patches: []PatchEntry,

    pub fn deinit(self: *TranscendentalTable, allocator: std.mem.Allocator) void {
        if (self.lut.len > 0) allocator.free(self.lut);
        if (self.small_delta.len > 0) allocator.free(self.small_delta);
        if (self.runs.len > 0) allocator.free(self.runs);
        if (self.patches.len > 0) allocator.free(self.patches);
        self.* = undefined;
    }

    pub fn lookup(self: *const TranscendentalTable, x_u32: u32) u32 {
        // 1. Exact patch override (binary search).
        if (self.patches.len > 0) {
            var lo: usize = 0;
            var hi: usize = self.patches.len;
            while (lo < hi) {
                const mid = lo + ((hi - lo) >> 1);
                const k = self.patches[mid].key;
                if (k == x_u32) return self.patches[mid].val;
                if (k < x_u32) lo = mid + 1 else hi = mid;
            }
        }
        // 2. Constant-value run (binary search).
        if (self.runs.len > 0) {
            var lo: usize = 0;
            var hi: usize = self.runs.len;
            while (lo < hi) {
                const mid = lo + ((hi - lo) >> 1);
                const r = self.runs[mid];
                const end_u64: u64 = @as(u64, r.start) + @as(u64, r.len);
                if (x_u32 < r.start) {
                    hi = mid;
                } else if (@as(u64, x_u32) >= end_u64) {
                    lo = mid + 1;
                } else {
                    return r.val;
                }
            }
        }
        // 3. Base predictor.
        return predict(self.op, self.lut, self.small_delta, x_u32) orelse CANONICAL_QNAN_BITS;
    }

    pub fn evalF32(self: *const TranscendentalTable, x: f32) f32 {
        return @bitCast(self.lookup(@bitCast(x)));
    }

    /// Reconstructs every output across `[0, 2^domain_bits)` strictly via `lookup()`, hashes the
    /// little-endian `u32` stream, and asserts exact agreement with `self.full_sha256`.
    pub fn selfVerify(self: *const TranscendentalTable) TableError!void {
        const total: u64 = @as(u64, 1) << @intCast(self.domain_bits);
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var buf: [4096]u8 = undefined;
        var pos: usize = 0;
        var x: u64 = 0;
        while (x < total) : (x += 1) {
            const y = self.lookup(@intCast(x));
            std.mem.writeInt(u32, buf[pos..][0..4], y, .little);
            pos += 4;
            if (pos == buf.len) {
                hasher.update(&buf);
                pos = 0;
            }
        }
        if (pos > 0) hasher.update(buf[0..pos]);
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        if (!std.mem.eql(u8, &digest, &self.full_sha256)) {
            return TableError.SelfVerifyMismatch;
        }
    }

    pub fn serializedSize(self: *const TranscendentalTable) usize {
        return HEADER_BYTES +
            self.lut.len * 4 +
            self.small_delta.len +
            self.runs.len * 12 +
            self.patches.len * 8;
    }

    pub fn serialize(self: *const TranscendentalTable, allocator: std.mem.Allocator) ![]u8 {
        const total = self.serializedSize();
        const out = try allocator.alloc(u8, total);
        errdefer allocator.free(out);

        @memcpy(out[0..4], &MAGIC);
        std.mem.writeInt(u32, out[4..8], TABLE_SCHEMA_REV, .little);
        out[8] = @backingInt(self.op);
        out[9] = @backingInt(self.chip);
        out[10] = if (self.small_delta.len > 0) 1 else 0;
        out[11] = 0;
        @memcpy(out[12..44], &self.full_sha256);
        @memcpy(out[44..76], &self.hsaco_sha256);
        std.mem.writeInt(u32, out[76..80], @intCast(self.lut.len), .little);
        std.mem.writeInt(u32, out[80..84], @intCast(self.small_delta.len), .little);
        std.mem.writeInt(u32, out[84..88], @intCast(self.runs.len), .little);
        std.mem.writeInt(u32, out[88..92], @intCast(self.patches.len), .little);
        std.mem.writeInt(u32, out[92..96], self.domain_bits, .little);
        std.mem.writeInt(u64, out[96..104], 0, .little);

        var off: usize = HEADER_BYTES;
        for (self.lut) |v| {
            std.mem.writeInt(u32, out[off..][0..4], v, .little);
            off += 4;
        }
        if (self.small_delta.len > 0) {
            @memcpy(out[off..][0..self.small_delta.len], self.small_delta);
            off += self.small_delta.len;
        }
        for (self.runs) |r| {
            std.mem.writeInt(u32, out[off..][0..4], r.start, .little);
            std.mem.writeInt(u32, out[off + 4 ..][0..4], r.len, .little);
            std.mem.writeInt(u32, out[off + 8 ..][0..4], r.val, .little);
            off += 12;
        }
        for (self.patches) |p| {
            std.mem.writeInt(u32, out[off..][0..4], p.key, .little);
            std.mem.writeInt(u32, out[off + 4 ..][0..4], p.val, .little);
            off += 8;
        }
        std.debug.assert(off == total);
        return out;
    }

    pub fn deserialize(allocator: std.mem.Allocator, bytes: []const u8) TableError!TranscendentalTable {
        if (bytes.len < HEADER_BYTES) return TableError.UnexpectedSize;
        if (!std.mem.eql(u8, bytes[0..4], &MAGIC)) return TableError.InvalidMagic;
        const version = std.mem.readInt(u32, bytes[4..8], .little);
        if (version != TABLE_SCHEMA_REV) return TableError.UnsupportedVersion;

        const op = std.enums.fromInt(UnaryOp, bytes[8]) orelse return TableError.InvalidOp;
        const chip = std.enums.fromInt(ChipId, bytes[9]) orelse return TableError.InvalidChip;
        const has_small_delta = bytes[10];
        if (has_small_delta > 1 or bytes[11] != 0) return TableError.InvalidHeader;

        var full_sha256: [32]u8 = undefined;
        @memcpy(&full_sha256, bytes[12..44]);
        var hsaco_sha256: [32]u8 = undefined;
        @memcpy(&hsaco_sha256, bytes[44..76]);

        const lut_count = std.mem.readInt(u32, bytes[76..80], .little);
        const small_delta_bytes = std.mem.readInt(u32, bytes[80..84], .little);
        const run_count = std.mem.readInt(u32, bytes[84..88], .little);
        const patch_count = std.mem.readInt(u32, bytes[88..92], .little);
        const domain_bits = std.mem.readInt(u32, bytes[92..96], .little);
        const reserved2 = std.mem.readInt(u64, bytes[96..104], .little);

        if (reserved2 != 0 or domain_bits == 0 or domain_bits > 32) return TableError.InvalidHeader;
        if (has_small_delta == 0 and small_delta_bytes != 0) return TableError.InvalidHeader;
        if (has_small_delta == 1 and (op != .exp or small_delta_bytes != EXP_SMALL_DELTA_BYTES)) {
            return TableError.InvalidHeader;
        }
        if (lut_count != 0 and lut_count != op.baseLutCount()) return TableError.InvalidHeader;

        const expected_size: u64 = @as(u64, HEADER_BYTES) +
            @as(u64, lut_count) * 4 +
            @as(u64, small_delta_bytes) +
            @as(u64, run_count) * 12 +
            @as(u64, patch_count) * 8;
        if (expected_size != bytes.len) return TableError.UnexpectedSize;

        const lut: []u32 = if (lut_count > 0) try allocator.alloc(u32, lut_count) else &.{};
        errdefer if (lut.len > 0) allocator.free(lut);
        const small_delta: []u8 = if (small_delta_bytes > 0) try allocator.alloc(u8, small_delta_bytes) else &.{};
        errdefer if (small_delta.len > 0) allocator.free(small_delta);
        const runs: []ConstantRun = if (run_count > 0) try allocator.alloc(ConstantRun, run_count) else &.{};
        errdefer if (runs.len > 0) allocator.free(runs);
        const patches: []PatchEntry = if (patch_count > 0) try allocator.alloc(PatchEntry, patch_count) else &.{};
        errdefer if (patches.len > 0) allocator.free(patches);

        var off: usize = HEADER_BYTES;
        for (lut) |*v| {
            v.* = std.mem.readInt(u32, bytes[off..][0..4], .little);
            off += 4;
        }
        if (small_delta.len > 0) {
            @memcpy(small_delta, bytes[off..][0..small_delta.len]);
            off += small_delta.len;
        }
        var prev_run_end: u64 = 0;
        for (runs, 0..) |*r, i| {
            r.start = std.mem.readInt(u32, bytes[off..][0..4], .little);
            r.len = std.mem.readInt(u32, bytes[off + 4 ..][0..4], .little);
            r.val = std.mem.readInt(u32, bytes[off + 8 ..][0..4], .little);
            off += 12;
            const end_u64 = @as(u64, r.start) + @as(u64, r.len);
            if (r.len == 0 or end_u64 > (@as(u64, 1) << 32)) return TableError.UnsortedOrOverlappingRuns;
            if (i > 0 and @as(u64, r.start) < prev_run_end) return TableError.UnsortedOrOverlappingRuns;
            prev_run_end = end_u64;
        }
        var prev_key: u32 = 0;
        for (patches, 0..) |*p, i| {
            p.key = std.mem.readInt(u32, bytes[off..][0..4], .little);
            p.val = std.mem.readInt(u32, bytes[off + 4 ..][0..4], .little);
            off += 8;
            if (i > 0 and p.key <= prev_key) return TableError.UnsortedOrDuplicatePatches;
            prev_key = p.key;
        }

        return .{
            .op = op,
            .chip = chip,
            .domain_bits = domain_bits,
            .full_sha256 = full_sha256,
            .hsaco_sha256 = hsaco_sha256,
            .lut = lut,
            .small_delta = small_delta,
            .runs = runs,
            .patches = patches,
        };
    }

    pub fn deserializeVerified(
        allocator: std.mem.Allocator,
        bytes: []const u8,
        expected_file_sha256_hex: []const u8,
    ) TableError!TranscendentalTable {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
        const got_hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &got_hex, expected_file_sha256_hex)) {
            return TableError.FileSha256Mismatch;
        }
        return deserialize(allocator, bytes);
    }
};

/// Single-owner unary transcendental evaluator for RDNA CPU references:
/// uses verified `QST1` hardware tables when supplied (0-ULP bit-exact with hardware),
/// falling back to `ieeeF64Ref` for host CI unit tests before/without table files.
pub const UnaryOracle = struct {
    rcp: ?*const TranscendentalTable = null,
    rsq: ?*const TranscendentalTable = null,
    exp: ?*const TranscendentalTable = null,
    log: ?*const TranscendentalTable = null,

    pub const IEEE_FALLBACK: UnaryOracle = .{};

    pub inline fn evalF32(self: UnaryOracle, comptime op: UnaryOp, x: f32) f32 {
        const tbl = switch (op) {
            .rcp => self.rcp,
            .rsq => self.rsq,
            .exp => self.exp,
            .log => self.log,
        };
        if (tbl) |t| return t.evalF32(x);
        return @bitCast(ieeeF64Ref(op, @bitCast(x)));
    }
};

/// Streaming builder that consumes contiguous GPU output chunks (`base_u32 .. base_u32 + len`),
/// computes `full_sha256`, records coalesced constant runs / exact patches (and `exp` 2-bit small
/// deltas), and tracks per-exponent mismatch counts for diagnostics.
pub const TableBuilder = struct {
    allocator: std.mem.Allocator,
    op: UnaryOp,
    chip: ChipId,
    domain_bits: u32,
    hsaco_sha256: [32]u8,
    max_patches: usize,
    lut: []u32,
    small_delta: []u8,
    runs: std.ArrayListUnmanaged(ConstantRun) = .empty,
    patches: std.ArrayListUnmanaged(PatchEntry) = .empty,
    hasher: std.crypto.hash.sha2.Sha256 = std.crypto.hash.sha2.Sha256.init(.{}),
    next_expected_x: u64 = 0,
    exp_mismatches: [256]u64 = @splat(0),
    exp_first_mm: [256]?SampleMismatch = @splat(null),
    patch_limit_hit: bool = false,

    // Active pending constant-run state (flushed when broken or on `finish`).
    pending_active: bool = false,
    pending_start: u32 = 0,
    pending_len: u32 = 0,
    pending_val: u32 = 0,

    pub const SampleMismatch = struct {
        x: u32,
        got: u32,
        pred: u32,
    };

    pub fn init(
        allocator: std.mem.Allocator,
        op: UnaryOp,
        chip: ChipId,
        domain_bits: u32,
        hsaco_sha256: [32]u8,
        use_lut: bool,
        use_exp_small_delta: bool,
        max_patches: usize,
    ) !TableBuilder {
        const lut: []u32 = if (use_lut) try allocator.alloc(u32, op.baseLutCount()) else &.{};
        errdefer if (lut.len > 0) allocator.free(lut);
        if (lut.len > 0) @memset(lut, 0);

        const small_delta: []u8 = if (use_exp_small_delta and op == .exp)
            try allocator.alloc(u8, EXP_SMALL_DELTA_BYTES)
        else
            &.{};
        errdefer if (small_delta.len > 0) allocator.free(small_delta);
        if (small_delta.len > 0) @memset(small_delta, 0);

        return .{
            .allocator = allocator,
            .op = op,
            .chip = chip,
            .domain_bits = domain_bits,
            .hsaco_sha256 = hsaco_sha256,
            .max_patches = max_patches,
            .lut = lut,
            .small_delta = small_delta,
        };
    }

    pub fn deinit(self: *TableBuilder) void {
        if (self.lut.len > 0) self.allocator.free(self.lut);
        if (self.small_delta.len > 0) self.allocator.free(self.small_delta);
        self.runs.deinit(self.allocator);
        self.patches.deinit(self.allocator);
        self.* = undefined;
    }

    fn flushPending(self: *TableBuilder) !void {
        if (!self.pending_active) return;
        self.pending_active = false;
        if (self.pending_len >= 3) {
            if (self.runs.items.len + self.patches.items.len >= self.max_patches) {
                self.patch_limit_hit = true;
                return;
            }
            try self.runs.append(self.allocator, .{
                .start = self.pending_start,
                .len = self.pending_len,
                .val = self.pending_val,
            });
        } else {
            var i: u32 = 0;
            while (i < self.pending_len) : (i += 1) {
                if (self.runs.items.len + self.patches.items.len >= self.max_patches) {
                    self.patch_limit_hit = true;
                    return;
                }
                try self.patches.append(self.allocator, .{
                    .key = self.pending_start + i,
                    .val = self.pending_val,
                });
            }
        }
    }

    fn recordMismatch(self: *TableBuilder, x_u32: u32, got_u32: u32, pred_u32: u32) !void {
        const e: usize = @intCast((x_u32 >> 23) & 0xFF);
        self.exp_mismatches[e] += 1;
        if (self.exp_first_mm[e] == null) {
            self.exp_first_mm[e] = .{ .x = x_u32, .got = got_u32, .pred = pred_u32 };
        }
        if (self.patch_limit_hit) return;

        if (self.pending_active and
            self.pending_val == got_u32 and
            @as(u64, self.pending_start) + @as(u64, self.pending_len) == @as(u64, x_u32))
        {
            self.pending_len += 1;
            return;
        }
        try self.flushPending();
        if (self.patch_limit_hit) return;
        self.pending_active = true;
        self.pending_start = x_u32;
        self.pending_len = 1;
        self.pending_val = got_u32;
    }

    pub fn feedChunk(self: *TableBuilder, base_u32: u32, outputs: []const u32) !void {
        std.debug.assert(@as(u64, base_u32) == self.next_expected_x);
        // Hash raw little-endian bytes for full-domain SHA-256.
        var le_buf: [4096]u8 = undefined;
        var pos: usize = 0;
        for (outputs) |v| {
            std.mem.writeInt(u32, le_buf[pos..][0..4], v, .little);
            pos += 4;
            if (pos == le_buf.len) {
                self.hasher.update(&le_buf);
                pos = 0;
            }
        }
        if (pos > 0) self.hasher.update(le_buf[0..pos]);

        for (outputs, 0..) |got, i| {
            const x_u32: u32 = base_u32 + @as(u32, @intCast(i));

            // Special path for `.exp` small-delta 2-bit table (`e in 103..126`).
            if (self.op == .exp and self.small_delta.len == EXP_SMALL_DELTA_BYTES) {
                if (expSmallDeltaBitIndex(x_u32)) |idx| {
                    const ref = ieeeF64Ref(.exp, x_u32);
                    if (got == ref) {
                        setTwoBit(self.small_delta, idx, 0);
                        try self.flushPending();
                        continue;
                    } else if (got == ref +% 1) {
                        setTwoBit(self.small_delta, idx, 1);
                        try self.flushPending();
                        continue;
                    } else if (got == ref -% 1) {
                        setTwoBit(self.small_delta, idx, 2);
                        try self.flushPending();
                        continue;
                    } else {
                        setTwoBit(self.small_delta, idx, 3);
                        try self.recordMismatch(x_u32, got, ref);
                        continue;
                    }
                }
            }

            const pred = predict(self.op, self.lut, &.{}, x_u32).?;
            if (got == pred) {
                try self.flushPending();
            } else {
                try self.recordMismatch(x_u32, got, pred);
            }
        }
        self.next_expected_x += outputs.len;
    }

    pub fn finalizeFullSha256(self: *TableBuilder) [32]u8 {
        var digest: [32]u8 = undefined;
        var copy = self.hasher;
        copy.final(&digest);
        return digest;
    }

    /// Consumes the builder's buffers into a `TranscendentalTable` and runs `selfVerify()`.
    pub fn finishVerified(self: *TableBuilder) TableError!TranscendentalTable {
        try self.flushPending();
        if (self.patch_limit_hit) return TableError.PatchLimitExceeded;

        const full_sha = self.finalizeFullSha256();
        const runs_slice = try self.runs.toOwnedSlice(self.allocator);
        const patches_slice = self.patches.toOwnedSlice(self.allocator) catch |err| {
            self.allocator.free(runs_slice);
            return err;
        };

        var tbl = TranscendentalTable{
            .op = self.op,
            .chip = self.chip,
            .domain_bits = self.domain_bits,
            .full_sha256 = full_sha,
            .hsaco_sha256 = self.hsaco_sha256,
            .lut = self.lut,
            .small_delta = self.small_delta,
            .runs = runs_slice,
            .patches = patches_slice,
        };
        // Transfer ownership out of builder so `builder.deinit()` does not double-free.
        self.lut = &.{};
        self.small_delta = &.{};

        errdefer tbl.deinit(self.allocator);
        try tbl.selfVerify();
        return tbl;
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

test "transcendental_table: roundtrip serialize/deserialize, selfVerify, run coalescing, and tamper fail-closed" {
    const a = std.testing.allocator;
    const domain_bits: u32 = 12; // 4096 inputs for fast exhaustive selfVerify
    const count: usize = 1 << domain_bits;

    for ([_]UnaryOp{ .rcp, .rsq, .exp, .log }) |op| {
        var hsaco_sha: [32]u8 = @splat(@backingInt(op) + 0x11);
        var builder = try TableBuilder.init(a, op, .gfx1151, domain_bits, hsaco_sha, false, false, 1024);
        defer builder.deinit();

        const outputs = try a.alloc(u32, count);
        defer a.free(outputs);
        for (0..count) |i| {
            const x: u32 = @intCast(i);
            var y = predict(op, &.{}, &.{}, x).?;
            // Plant a 10-element constant run and two 1-ULP single patches.
            if (i >= 100 and i < 110) {
                y = 0x3F80_0007;
            } else if (i == 500 or i == 2049) {
                y = y +% 1;
            }
            outputs[i] = y;
        }
        try builder.feedChunk(0, outputs[0..2048]);
        try builder.feedChunk(2048, outputs[2048..count]);

        var tbl = try builder.finishVerified();
        defer tbl.deinit(a);

        try std.testing.expect(tbl.runs.len >= 1);
        try std.testing.expect(tbl.patches.len >= 2);
        for (0..count) |i| {
            try std.testing.expectEqual(outputs[i], tbl.lookup(@intCast(i)));
        }

        const bytes = try tbl.serialize(a);
        defer a.free(bytes);

        var file_digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(bytes, &file_digest, .{});
        const file_hex = std.fmt.bytesToHex(file_digest, .lower);

        var loaded = try TranscendentalTable.deserializeVerified(a, bytes, &file_hex);
        defer loaded.deinit(a);
        try loaded.selfVerify();
        for (0..count) |i| {
            try std.testing.expectEqual(outputs[i], loaded.lookup(@intCast(i)));
        }

        // Red test: 1-bit flip in serialized bytes must fail verified load.
        const tampered = try a.dupe(u8, bytes);
        defer a.free(tampered);
        tampered[bytes.len - 1] ^= 0x01;
        try std.testing.expectError(
            TableError.FileSha256Mismatch,
            TranscendentalTable.deserializeVerified(a, tampered, &file_hex),
        );

        // Red test: truncated payload fails closed.
        try std.testing.expectError(
            TableError.UnexpectedSize,
            TranscendentalTable.deserialize(a, bytes[0 .. bytes.len - 1]),
        );

        // Red test: corrupted `full_sha256` fails `selfVerify()`.
        loaded.full_sha256[0] ^= 0xFF;
        try std.testing.expectError(TableError.SelfVerifyMismatch, loaded.selfVerify());
        _ = &hsaco_sha;
    }
}

test "transcendental_table: exp small-delta 2-bit encoding handles -1/0/+1/escape exact bits" {
    var delta_buf: [4]u8 = @splat(0);
    setTwoBit(&delta_buf, 0, 0);
    setTwoBit(&delta_buf, 1, 1);
    setTwoBit(&delta_buf, 2, 2);
    setTwoBit(&delta_buf, 3, 3);
    setTwoBit(&delta_buf, 7, 2);
    try std.testing.expectEqual(@as(u2, 0), getTwoBit(&delta_buf, 0));
    try std.testing.expectEqual(@as(u2, 1), getTwoBit(&delta_buf, 1));
    try std.testing.expectEqual(@as(u2, 2), getTwoBit(&delta_buf, 2));
    try std.testing.expectEqual(@as(u2, 3), getTwoBit(&delta_buf, 3));
    try std.testing.expectEqual(@as(u2, 2), getTwoBit(&delta_buf, 7));
    try std.testing.expectEqual(@as(?usize, null), expSmallDeltaBitIndex(0x3F80_0000)); // e=127
    try std.testing.expectEqual(@as(?usize, 0), expSmallDeltaBitIndex(EXP_SMALL_MIN_E << 23));
}

test "transcendental_table: finishVerified selfVerify failure frees cleanly without double-free" {
    const a = std.testing.allocator;
    const domain_bits: u32 = 10; // 1024 inputs
    const count: usize = 1 << domain_bits;
    const hsaco_sha: [32]u8 = @splat(0x42);

    var builder = try TableBuilder.init(a, .rcp, .gfx1151, domain_bits, hsaco_sha, false, false, 64);
    defer builder.deinit();

    const outputs = try a.alloc(u32, count);
    defer a.free(outputs);
    for (0..count) |i| {
        var y = ieeeF64Ref(.rcp, @intCast(i));
        if (i >= 10 and i < 16) {
            y = 0x3F80_0009; // run
        } else if (i == 42) {
            y = y +% 1; // patch
        }
        outputs[i] = y;
    }
    try builder.feedChunk(0, outputs);
    try std.testing.expect(builder.runs.items.len >= 1);
    try std.testing.expect(builder.patches.items.len >= 1);

    // Tamper a patch after hashing so `selfVerify()` fails inside `finishVerified()`.
    // Must return `SelfVerifyMismatch` with zero double-free and zero leak under `std.testing.allocator`.
    builder.patches.items[0].val ^= 0x1;
    try std.testing.expectError(TableError.SelfVerifyMismatch, builder.finishVerified());
}

test "transcendental_table: max_patches caps runs as well as single patches" {
    const a = std.testing.allocator;
    const hsaco_sha: [32]u8 = @splat(0x33);
    var builder = try TableBuilder.init(a, .rcp, .gfx1151, 8, hsaco_sha, false, false, 1);
    defer builder.deinit();

    var outputs: [256]u32 = undefined;
    for (0..256) |i| {
        outputs[i] = ieeeF64Ref(.rcp, @intCast(i));
    }
    // Two disjoint 4-element runs exceed max_patches=1.
    for (10..14) |i| outputs[i] = 0x3F80_0001;
    for (20..24) |i| outputs[i] = 0x3F80_0002;
    try builder.feedChunk(0, &outputs);
    try std.testing.expectError(TableError.PatchLimitExceeded, builder.finishVerified());
}

test "transcendental_table: full-domain LUT predict/lookup across exponent bands and exp small-delta codes 0/1/2/3" {
    const a = std.testing.allocator;
    const sampled_mants = [_]u32{ 0, 1, 0x00_0007, 0x12_3456, 0x3F_FFFF, 0x40_0000, 0x7F_FFFF };

    // 1. `.rcp` LUT branch: plant a 1-ULP quirk in `lut[m]` at e=127, verify exponent scaling
    //    `out_e = base_e + 127 - e` across signs and exponent bands (kills `127 -> 128` mutant).
    {
        const lut = try a.alloc(u32, MANTISSA_COUNT);
        defer a.free(lut);
        @memset(lut, 0);
        for (sampled_mants) |m| {
            // Quirk LSB of mantissa (keeping exponent intact) so LUT path differs from `ieeeF64Ref`.
            lut[m] = ieeeF64Ref(.rcp, 0x3F80_0000 | m) ^ 1;
        }
        const tbl = TranscendentalTable{
            .op = .rcp,
            .chip = .gfx1151,
            .domain_bits = 32,
            .full_sha256 = @splat(0),
            .hsaco_sha256 = @splat(0),
            .lut = lut,
            .small_delta = &.{},
            .runs = &.{},
            .patches = &.{},
        };
        for ([_]u32{ 0, 1 }) |sign| {
            for ([_]u32{ 2, 10, 64, 126, 127, 128, 200, 252 }) |e| {
                for (sampled_mants) |m| {
                    const x: u32 = (sign << 31) | (e << 23) | m;
                    const want = ieeeF64Ref(.rcp, x) ^ 1;
                    try std.testing.expectEqual(@as(?u32, want), predict(.rcp, lut, &.{}, x));
                    try std.testing.expectEqual(want, tbl.lookup(x));
                }
            }
        }
        // Out-of-band exponents (`e < 2` or `e > 252`) fall back to `ieeeF64Ref`.
        try std.testing.expectEqual(
            @as(?u32, ieeeF64Ref(.rcp, (1 << 23) | 0x12_3456)),
            predict(.rcp, lut, &.{}, (1 << 23) | 0x12_3456),
        );
        try std.testing.expectEqual(
            @as(?u32, ieeeF64Ref(.rcp, (253 << 23) | 0x12_3456)),
            predict(.rcp, lut, &.{}, (253 << 23) | 0x12_3456),
        );
    }

    // 2. `.rsq` LUT branch: distinct quirks for even (`e=126`) vs odd (`e=127`) exponent parities.
    {
        const lut = try a.alloc(u32, 2 * MANTISSA_COUNT);
        defer a.free(lut);
        @memset(lut, 0);
        for (sampled_mants) |m| {
            lut[m] = ieeeF64Ref(.rsq, 0x3F00_0000 | m) ^ 1; // even biased e=126
            lut[MANTISSA_COUNT + m] = ieeeF64Ref(.rsq, 0x3F80_0000 | m) ^ 2; // odd biased e=127
        }
        for ([_]u32{ 2, 3, 124, 125, 126, 127, 128, 129, 252, 253 }) |e| {
            const quirk: u32 = if ((e & 1) == 0) 1 else 2;
            for (sampled_mants) |m| {
                const x: u32 = (e << 23) | m;
                const want = ieeeF64Ref(.rsq, x) ^ quirk;
                try std.testing.expectEqual(@as(?u32, want), predict(.rsq, lut, &.{}, x));
            }
        }
    }

    // 3. `.log` LUT branch: plant 1-ULP quirk in `lut[m]` at e=127, verify floor `logAddFloorF32(k, lut[m])`,
    //    negative -> `-qNaN (0xFFC00000)`, NaN passthrough, and denorms -> `-Inf`.
    {
        const lut = try a.alloc(u32, MANTISSA_COUNT);
        defer a.free(lut);
        @memset(lut, 0);
        for (sampled_mants) |m| {
            lut[m] = ieeeF64Ref(.log, 0x3F80_0000 | m) ^ 1;
        }
        for ([_]u32{ 1, 50, 126, 127, 128, 200, 254 }) |e| {
            const k: i32 = @as(i32, @intCast(e)) - 127;
            for (sampled_mants) |m| {
                const x: u32 = (e << 23) | m;
                const want: u32 = logAddFloorF32(k, lut[m]);
                try std.testing.expectEqual(@as(?u32, want), predict(.log, lut, &.{}, x));
            }
        }
        // Negative normal and `-Inf` return `-qNaN (0xFFC00000)`; `+Inf` returns `+Inf`; NaNs pass through.
        try std.testing.expectEqual(@as(?u32, NEG_QNAN_BITS), predict(.log, lut, &.{}, 0xBF80_0000));
        try std.testing.expectEqual(@as(?u32, NEG_QNAN_BITS), predict(.log, lut, &.{}, NEG_INF_BITS));
        try std.testing.expectEqual(@as(?u32, POS_INF_BITS), predict(.log, lut, &.{}, POS_INF_BITS));
        try std.testing.expectEqual(@as(?u32, 0x7F80_0001), predict(.log, lut, &.{}, 0x7F80_0001));
        try std.testing.expectEqual(@as(?u32, 0xFFC0_0007), predict(.log, lut, &.{}, 0xFFC0_0007));
        try std.testing.expectEqual(@as(?u32, NEG_INF_BITS), predict(.log, lut, &.{}, 0x0000_0001));
        try std.testing.expectEqual(@as(?u32, NEG_INF_BITS), predict(.log, lut, &.{}, 0x8000_0001));
        // Positive witness (k = 1): floor truncates toward 0 (`0x3FC0_0001`), whereas RNE rounds up (`0x3FC0_0002`).
        const base_pos_witness: u32 = 0x3F00_0003; // 0.5 + 3 * 2^-24
        try std.testing.expectEqual(@as(u32, 0x3FC0_0001), logAddFloorF32(1, base_pos_witness));
        // Negative witness (k = -126, tiny positive base_f): floor rounds toward `-Inf` (`0xC2FC_0000` = -126.0),
        // carrying across the mantissa boundary from RTZ (`0xC2FB_FFFF`).
        try std.testing.expectEqual(@as(u32, 0xC2FC_0000), logAddFloorF32(-126, 0x3438_AA3B));
    }

    // 4. `.exp` LUT branch (`e >= 127`) AND `small_delta` 2-bit encode/decode/escape (`e in 103..126`).
    {
        const hsaco_sha: [32]u8 = @splat(0x77);
        var builder = try TableBuilder.init(a, .exp, .gfx1151, 32, hsaco_sha, true, true, 64);
        defer builder.deinit();

        // Populate `.exp` base LUT at exact fractional indices for `x = 2.5` (`frac=0.5`, `f_idx=0x400000`)
        // and `x = -3.75` (`fl=-4`, `frac=0.25`, `f_idx=0x200000`).
        const idx_half: u32 = 0x40_0000;
        const idx_quarter: u32 = 0x20_0000;
        builder.lut[idx_half] = ieeeF64Ref(.exp, 0x3F80_0000 | idx_half) ^ 1;
        builder.lut[idx_quarter] = ieeeF64Ref(.exp, 0x3F80_0000 | idx_quarter) ^ 1;

        const x_pos: u32 = @bitCast(@as(f32, 2.5));
        const x_neg: u32 = @bitCast(@as(f32, -3.75));
        try std.testing.expectEqual(@as(?u32, ieeeF64Ref(.exp, x_pos) ^ 1), predict(.exp, builder.lut, builder.small_delta, x_pos));
        try std.testing.expectEqual(@as(?u32, ieeeF64Ref(.exp, x_neg) ^ 1), predict(.exp, builder.lut, builder.small_delta, x_neg));

        // Exercise `TableBuilder.feedChunk` on `e = EXP_SMALL_MIN_E` (103) and `e = EXP_SMALL_MAX_E` (126),
        // both signs, covering all four 2-bit codes (0: ref, 1: ref+%1, 2: ref-%1, 3: escape->patch).
        // Kills `code 1 -> ref +% 2` mutant directly.
        const base_e103: u32 = EXP_SMALL_MIN_E << 23;
        const refs = [4]u32{
            ieeeF64Ref(.exp, base_e103 + 0),
            ieeeF64Ref(.exp, base_e103 + 1),
            ieeeF64Ref(.exp, base_e103 + 2),
            ieeeF64Ref(.exp, base_e103 + 3),
        };
        const simulated = [4]u32{
            refs[0], // code 0: exact
            refs[1] +% 1, // code 1: +1 ULP
            refs[2] -% 1, // code 2: -1 ULP
            refs[3] +% 5, // code 3: escape -> recorded in patches
        };
        builder.next_expected_x = base_e103;
        try builder.feedChunk(base_e103, &simulated);
        try builder.flushPending();

        // Check encoded 2-bit codes.
        for (0..4) |k| {
            const idx = expSmallDeltaBitIndex(base_e103 + @as(u32, @intCast(k))).?;
            try std.testing.expectEqual(@as(u2, @intCast(k)), getTwoBit(builder.small_delta, idx));
        }
        // Only the code-3 escape creates a patch.
        try std.testing.expectEqual(@as(usize, 1), builder.patches.items.len);
        try std.testing.expectEqual(base_e103 + 3, builder.patches.items[0].key);
        try std.testing.expectEqual(simulated[3], builder.patches.items[0].val);

        // `predict()` returns exact values for codes 0/1/2 and `null` for code 3.
        try std.testing.expectEqual(@as(?u32, simulated[0]), predict(.exp, builder.lut, builder.small_delta, base_e103 + 0));
        try std.testing.expectEqual(@as(?u32, simulated[1]), predict(.exp, builder.lut, builder.small_delta, base_e103 + 1));
        try std.testing.expectEqual(@as(?u32, simulated[2]), predict(.exp, builder.lut, builder.small_delta, base_e103 + 2));
        try std.testing.expectEqual(@as(?u32, null), predict(.exp, builder.lut, builder.small_delta, base_e103 + 3));

        // `TranscendentalTable.lookup()` reconstructs all 4 values bit-identically (code 3 hits patch).
        const tbl = TranscendentalTable{
            .op = .exp,
            .chip = .gfx1151,
            .domain_bits = 32,
            .full_sha256 = @splat(0),
            .hsaco_sha256 = hsaco_sha,
            .lut = builder.lut,
            .small_delta = builder.small_delta,
            .runs = builder.runs.items,
            .patches = builder.patches.items,
        };
        for (0..4) |k| {
            try std.testing.expectEqual(simulated[k], tbl.lookup(base_e103 + @as(u32, @intCast(k))));
        }

        // Also check negative sign + upper exponent bound (`e = EXP_SMALL_MAX_E = 126`).
        const neg_e126: u32 = (1 << 31) | (EXP_SMALL_MAX_E << 23) | 0x55_AA00;
        const neg_ref = ieeeF64Ref(.exp, neg_e126);
        const neg_idx = expSmallDeltaBitIndex(neg_e126).?;
        setTwoBit(builder.small_delta, neg_idx, 1);
        try std.testing.expectEqual(@as(?u32, neg_ref +% 1), predict(.exp, builder.lut, builder.small_delta, neg_e126));
        setTwoBit(builder.small_delta, neg_idx, 2);
        try std.testing.expectEqual(@as(?u32, neg_ref -% 1), predict(.exp, builder.lut, builder.small_delta, neg_e126));
    }
}
