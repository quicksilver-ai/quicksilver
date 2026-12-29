// SPDX-License-Identifier: Apache-2.0
//! Single-owner HINT2–HINT6 v2 (`b256-plane`, zero-LUT half-bits formula) format table,
//! exact CPU reference decoder, and generated C++ header (`qs_hint_v2_params.h`).
//!
//! Pinned upstream provenance:
//!   - `davidtai/turbonax#301/#311` (`66db5817`): `tools/quantize/formats/formula_lut.py`,
//!     `tools/quantize/formats/block_lut.py`, `tools/quantize/hint_v2.py`, `docs/formats/hint-v2.md`
//!   - `davidtai/turbonax#310` (`9b7f0490`): `groups/nax_int8/kernels/hint4v2_halfbits_decode.qkh.hpp`
//!
//! Single-table invariant: every GPU kernel in `packages/groups/` includes the header generated
//! by `PORTABLE_HEADER` (`packages/groups/formats/kernels/qs_hint_v2_params.h`), and host tests
//! verify byte-identity against the checked-in header plus exhaustive SHA-256 parity across all
//! 30,848 `(selector, code)` pairs (`128 + 2048 + 4096 + 8192 + 16384`) against Python `formula_lut.py`.

const std = @import("std");
const kernel_abi = @import("quickgroup_common_header").kernel_abi;
const op_contract = @import("op_contract");

pub const HintV2Spec = struct {
    bits: u8,
    group_size: u8,
    block_bytes: u16,
    mscales_block_bytes: u8,
    hi_plane_off: u16,
    step: u16,
    off: u16,
    n_scale: u8,
    n_shift: u8,
    b_off: u8,
    dm_bp: u8,
    k_scale_bits: u32,
    k_shift_bits: u32,
    format_id: []const u8,
    layout_id: []const u8,
    trunk_layout_id: []const u8,
    table_name: []const u8,
    table_sha256_hex: []const u8,

    pub fn nLevels(self: HintV2Spec) u32 {
        return @as(u32, 1) << @as(u5, @intCast(self.bits));
    }

    pub fn nMag(self: HintV2Spec) u32 {
        return @as(u32, 1) << @as(u5, @intCast(self.bits - 1));
    }

    pub fn nRows(self: HintV2Spec) u32 {
        return @as(u32, self.n_scale) * @as(u32, self.n_shift);
    }

    pub fn kScale(self: HintV2Spec) f32 {
        return @bitCast(self.k_scale_bits);
    }

    pub fn kShift(self: HintV2Spec) f32 {
        return @bitCast(self.k_shift_bits);
    }

    pub fn offPair(self: HintV2Spec) u32 {
        const o: u32 = self.off;
        return o | (o << 16);
    }
};

/// Single authoritative table for canonical HINT2–HINT6 v2 (`turbonax#301/#311` `66db5817`).
pub const HINT_V2_SPECS = [_]HintV2Spec{
    .{
        .bits = 2,
        .group_size = 8,
        .block_bytes = 64,
        .mscales_block_bytes = 20,
        .hi_plane_off = 64,
        .step = 1792,
        .off = 1536,
        .n_scale = 4,
        .n_shift = 8,
        .b_off = 3,
        .dm_bp = 44,
        .k_scale_bits = 0x473bda13, // 0x1.77b426p+15f
        .k_shift_bits = 0x40b11e12, // 0x1.623c24p+2f
        .format_id = "hint2v2-g8-m5",
        .layout_id = "L2G8M5-H256-B256F-V2",
        .trunk_layout_id = "L2G8M5-H256-B256F-RM-V2",
        .table_name = "halfbits-w2-s1792-o1536-ns4-nd8-b3-d44-abs",
        .table_sha256_hex = "e69cecb6748a8ff712b2b0082796c9d27fe0e279f5e1baf8e787066a50cac90f",
    },
    .{
        .bits = 3,
        .group_size = 16,
        .block_bytes = 96,
        .mscales_block_bytes = 16,
        .hi_plane_off = 64,
        .step = 672,
        .off = 320,
        .n_scale = 16,
        .n_shift = 16,
        .b_off = 10,
        .dm_bp = 26,
        .k_scale_bits = 0x46c912d0, // 0x1.9225a0p+14f
        .k_shift_bits = 0x3fdf467d, // 0x1.be8cfap+0f
        .format_id = "hint3v2-g16-m8",
        .layout_id = "L3G16M8-H256-B256F-V2",
        .trunk_layout_id = "L3G16M8-H256-B256F-RM-V2",
        .table_name = "halfbits-w3-s672-o320-ns16-nd16-b10-d26-abs",
        .table_sha256_hex = "3f50b2d71d453c717425d89ba359994a26c35f06d37eb0a9af24d373fd011cd5",
    },
    .{
        .bits = 4,
        .group_size = 16,
        .block_bytes = 128,
        .mscales_block_bytes = 16,
        .hi_plane_off = 128,
        .step = 384,
        .off = 192,
        .n_scale = 16,
        .n_shift = 16,
        .b_off = 13,
        .dm_bp = 18,
        .k_scale_bits = 0x46878358, // 0x1.0f06b0p+14f
        .k_shift_bits = 0x3fa50e0f, // 0x1.4a1c1ep+0f
        .format_id = "hint4v2-g16-m8",
        .layout_id = "L4G16M8-H256-B256F-V2",
        .trunk_layout_id = "L4G16M8-H256-B256F-RM-V2",
        .table_name = "halfbits-s384-o192-ns16-nd16-b13-d18-abs",
        .table_sha256_hex = "0e7a84528fea7ce9a4a66a2f9001367d61b5b54fcf74aed8bb216321232f629e",
    },
    .{
        .bits = 5,
        .group_size = 16,
        .block_bytes = 160,
        .mscales_block_bytes = 16,
        .hi_plane_off = 128,
        .step = 212,
        .off = 80,
        .n_scale = 16,
        .n_shift = 16,
        .b_off = 17,
        .dm_bp = 12,
        .k_scale_bits = 0x463f4e55, // 0x1.7e9caap+13f
        .k_shift_bits = 0x3f67dce4, // 0x1.cfb9c8p-1f
        .format_id = "hint5v2-g16-m8",
        .layout_id = "L5G16M8-H256-B256F-V2",
        .trunk_layout_id = "L5G16M8-H256-B256F-RM-V2",
        .table_name = "halfbits-w5-s212-o80-ns16-nd16-b17-d12-abs",
        .table_sha256_hex = "a50643c4eff5a3370f5ec71e71a6bb5d84c75056feb6d39565285c9edb389c49",
    },
    .{
        .bits = 6,
        .group_size = 16,
        .block_bytes = 192,
        .mscales_block_bytes = 16,
        .hi_plane_off = 128,
        .step = 104,
        .off = 40,
        .n_scale = 16,
        .n_shift = 16,
        .b_off = 18,
        .dm_bp = 8,
        .k_scale_bits = 0x463fbf28, // 0x1.7f7e50p+13f
        .k_shift_bits = 0x3f204cdd, // 0x1.4099bap-1f
        .format_id = "hint6v2-g16-m8",
        .layout_id = "L6G16M8-H256-B256F-V2",
        .trunk_layout_id = "L6G16M8-H256-B256F-RM-V2",
        .table_name = "halfbits-w6-s104-o40-ns16-nd16-b18-d08-abs",
        .table_sha256_hex = "f1d4fe8d38b5f297f87ab8d6604bcb7e40060e5a5776946ec65fb16e0a86b8b5",
    },
};

pub fn specForBits(bits: u8) ?HintV2Spec {
    for (HINT_V2_SPECS) |s| {
        if (s.bits == bits) return s;
    }
    return null;
}

/// Exact IEEE-754 binary16 bit pattern -> binary32 (preserves all subnormals, zero FTZ).
pub fn f16BitsToF32(h: u16) f32 {
    const f: f16 = @bitCast(h);
    return @floatCast(f);
}

/// Exact IEEE-754 round-to-nearest-even (`rint`) for `|x| <= 127`.
fn rintRneF32(x: f32) f32 {
    return @round(x) - blk: {
        // Zig `@round` is round-half-away-from-zero; tie-to-even adjustment for exact half-integers.
        const r = @round(x);
        const diff = @abs(x - r);
        if (diff == 0.5) {
            const ri: i32 = @intFromFloat(r);
            if ((ri & 1) != 0) break :blk if (r > 0.0) @as(f32, 1.0) else @as(f32, -1.0);
        }
        break :blk @as(f32, 0.0);
    };
}

/// Exact formula level `int8` for `(spec, sel, code)` matching `formula_lut.py:106-138` (`verify_f32_fma`).
pub fn decodeLevelI8(spec: HintV2Spec, sel: u8, code: u8) i8 {
    const mag_mask: u32 = spec.nMag() - 1;
    const t: u32 = @as(u32, code) & mag_mask;
    const sign: u32 = (@as(u32, code) >> @as(u5, @intCast(spec.bits - 1))) & 1;
    const bits16: u16 = @intCast((t * @as(u32, spec.step) + @as(u32, spec.off)) | (sign << 15));
    const h: f32 = f16BitsToF32(bits16);

    const m: u32 = @as(u32, sel) & (@as(u32, spec.n_scale) - 1);
    const k: u32 = @as(u32, sel) >> @as(u5, if (spec.n_scale == 4) 2 else 4);
    const ks = spec.kScale();
    const kd = spec.kShift();
    const s: f32 = @as(f32, @floatFromInt(m + spec.b_off)) * ks;
    const d: f32 = @mulAdd(f32, @as(f32, @floatFromInt(k)), 2.0 * kd, -@as(f32, @floatFromInt(@as(u32, spec.n_shift) - 1)) * kd);
    const q: f32 = rintRneF32(@mulAdd(f32, h, s, d));
    return @intFromFloat(q);
}

/// Packs 256 integer codes (`0..(2^bits - 1)`) into single-tensor `b256-plane` bytes (`32 * bits` bytes),
/// bit-exact with `tools/quantize/formats/block_lut.py::pack_codes_b256_plane`.
pub fn packBlock256Codes(spec: HintV2Spec, codes: *const [256]u8, out: []u8) void {
    std.debug.assert(out.len == spec.block_bytes);
    @memset(out, 0);
    switch (spec.bits) {
        2 => pack2bPlane(codes, 0, out[0..64]),
        3 => {
            pack2bPlane(codes, 0, out[0..64]);
            pack1bPlane(codes, 2, out[64..96]);
        },
        4 => pack4bPlane(codes, out[0..128]),
        5 => {
            pack4bPlane(codes, out[0..128]);
            pack1bPlane(codes, 4, out[128..160]);
        },
        6 => {
            pack4bPlane(codes, out[0..128]);
            pack2bPlane(codes, 4, out[128..192]);
        },
        else => unreachable,
    }
}

fn pack4bPlane(codes: *const [256]u8, out: *[128]u8) void {
    for (0..128) |i| {
        const lo = codes[2 * i] & 0x0F;
        const hi = codes[2 * i + 1] & 0x0F;
        out[i] = lo | (hi << 4);
    }
}

fn pack2bPlane(codes: *const [256]u8, shift: u3, out: *[64]u8) void {
    // `block_lut.py::_pack_2b_pair_interleaved_np`:
    //   byte 4g + 0: w0..w3;  byte 4g + 1: w8..w11;
    //   byte 4g + 2: w4..w7;  byte 4g + 3: w12..w15.
    for (0..16) |g| {
        const base = g * 16;
        const b0 = ((codes[base + 0] >> shift) & 3) | (((codes[base + 1] >> shift) & 3) << 2) |
            (((codes[base + 2] >> shift) & 3) << 4) | (((codes[base + 3] >> shift) & 3) << 6);
        const b1 = ((codes[base + 8] >> shift) & 3) | (((codes[base + 9] >> shift) & 3) << 2) |
            (((codes[base + 10] >> shift) & 3) << 4) | (((codes[base + 11] >> shift) & 3) << 6);
        const b2 = ((codes[base + 4] >> shift) & 3) | (((codes[base + 5] >> shift) & 3) << 2) |
            (((codes[base + 6] >> shift) & 3) << 4) | (((codes[base + 7] >> shift) & 3) << 6);
        const b3 = ((codes[base + 12] >> shift) & 3) | (((codes[base + 13] >> shift) & 3) << 2) |
            (((codes[base + 14] >> shift) & 3) << 4) | (((codes[base + 15] >> shift) & 3) << 6);
        out[4 * g + 0] = b0;
        out[4 * g + 1] = b1;
        out[4 * g + 2] = b2;
        out[4 * g + 3] = b3;
    }
}

fn pack1bPlane(codes: *const [256]u8, shift: u3, out: *[32]u8) void {
    for (0..16) |g| {
        const base = g * 16;
        var b0: u8 = 0;
        var b1: u8 = 0;
        for (0..8) |j| {
            const bit0: u8 = (codes[base + j] >> shift) & 1;
            const bit1: u8 = (codes[base + 8 + j] >> shift) & 1;
            b0 |= bit0 << @as(u3, @intCast(j));
            b1 |= bit1 << @as(u3, @intCast(j));
        }
        out[2 * g + 0] = b0;
        out[2 * g + 1] = b1;
    }
}

/// Packs 32 5-bit G8 selectors (`0..31`) into 20-byte split-plane `mscales` (`block_lut.py::pack_mscales_g8_m5`).
pub fn packBlock256MscalesG8M5(sels: *const [32]u8, out: *[20]u8) void {
    for (0..16) |i| {
        out[i] = (sels[2 * i] & 0x0F) | ((sels[2 * i + 1] & 0x0F) << 4);
    }
    var hi: u32 = 0;
    for (0..32) |g| {
        if (((sels[g] >> 4) & 1) != 0) hi |= @as(u32, 1) << @as(u5, @intCast(g));
    }
    std.mem.writeInt(u32, out[16..20], hi, .little);
}

/// Exact CPU reference unpack of one 256-weight `b256-plane` block -> 256 signed `int8` weights.
pub fn decodeBlock256ToI8(spec: HintV2Spec, codes_blk: []const u8, mscales_blk: []const u8, out_i8: *[256]i8) void {
    std.debug.assert(codes_blk.len == spec.block_bytes);
    std.debug.assert(mscales_blk.len == spec.mscales_block_bytes);
    var codes: [256]u8 = @splat(0);
    switch (spec.bits) {
        2 => unpack2bPlane(codes_blk[0..64], 0, &codes),
        3 => {
            unpack2bPlane(codes_blk[0..64], 0, &codes);
            unpack1bPlane(codes_blk[64..96], 2, &codes);
        },
        4 => unpack4bPlane(codes_blk[0..128], &codes),
        5 => {
            unpack4bPlane(codes_blk[0..128], &codes);
            unpack1bPlane(codes_blk[128..160], 4, &codes);
        },
        6 => {
            unpack4bPlane(codes_blk[0..128], &codes);
            unpack2bPlane(codes_blk[128..192], 4, &codes);
        },
        else => unreachable,
    }
    if (spec.bits == 2) {
        const hi = std.mem.readInt(u32, mscales_blk[16..20], .little);
        for (0..32) |g8| {
            const byte_v = mscales_blk[g8 >> 1];
            const lo4: u8 = if ((g8 & 1) == 0) (byte_v & 0x0F) else (byte_v >> 4);
            const top1: u8 = @intCast((hi >> @as(u5, @intCast(g8))) & 1);
            const sel: u8 = lo4 | (top1 << 4);
            for (0..8) |j| {
                out_i8[g8 * 8 + j] = decodeLevelI8(spec, sel, codes[g8 * 8 + j]);
            }
        }
    } else {
        for (0..16) |g16| {
            const sel = mscales_blk[g16];
            for (0..16) |j| {
                out_i8[g16 * 16 + j] = decodeLevelI8(spec, sel, codes[g16 * 16 + j]);
            }
        }
    }
}

fn unpack4bPlane(in: *const [128]u8, codes: *[256]u8) void {
    for (0..128) |i| {
        codes[2 * i] = in[i] & 0x0F;
        codes[2 * i + 1] = (in[i] >> 4) & 0x0F;
    }
}

fn unpack2bPlane(in: *const [64]u8, shift: u3, codes: *[256]u8) void {
    for (0..16) |g| {
        const base = g * 16;
        const b0 = in[4 * g + 0];
        const b1 = in[4 * g + 1];
        const b2 = in[4 * g + 2];
        const b3 = in[4 * g + 3];
        for (0..4) |j| {
            const s: u3 = @intCast(2 * j);
            codes[base + j] |= ((b0 >> s) & 3) << shift;
            codes[base + 8 + j] |= ((b1 >> s) & 3) << shift;
            codes[base + 4 + j] |= ((b2 >> s) & 3) << shift;
            codes[base + 12 + j] |= ((b3 >> s) & 3) << shift;
        }
    }
}

fn unpack1bPlane(in: *const [32]u8, shift: u3, codes: *[256]u8) void {
    for (0..16) |g| {
        const base = g * 16;
        const b0 = in[2 * g + 0];
        const b1 = in[2 * g + 1];
        for (0..8) |j| {
            const s: u3 = @intCast(j);
            codes[base + j] |= ((b0 >> s) & 1) << shift;
            codes[base + 8 + j] |= ((b1 >> s) & 1) << shift;
        }
    }
}

/// Minimal ABI parameter struct for `qs_fmt_hint_v2_unpack_b{2,3,4,5,6}_i8`.
pub const HintV2UnpackParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;

    /// Total number of 256-weight blocks across all rows (`total_rows * (K / 256)`).
    num_blocks: u32,
};

pub const PARAMS_TYPES = .{
    HintV2UnpackParams,
};

pub const HEADER_PATH: []const u8 = "packages/groups/formats/kernels/qs_hint_v2_params.h";
pub const HEADER_MARKER: []const u8 = "#include \"qs_hint_v2_params.h\"";

fn specMacros(comptime s: HintV2Spec) []const u8 {
    return std.fmt.comptimePrint(
        \\#define QS_HINT_V2_B{d}_GROUP_SIZE      {d}u
        \\#define QS_HINT_V2_B{d}_BLOCK_BYTES     {d}u
        \\#define QS_HINT_V2_B{d}_MSCALES_BYTES   {d}u
        \\#define QS_HINT_V2_B{d}_HI_PLANE_OFF    {d}u
        \\#define QS_HINT_V2_B{d}_STEP            {d}u
        \\#define QS_HINT_V2_B{d}_OFF             {d}u
        \\#define QS_HINT_V2_B{d}_OFF_PAIR        0x{x:0>8}u
        \\#define QS_HINT_V2_B{d}_N_SCALE         {d}u
        \\#define QS_HINT_V2_B{d}_N_SHIFT         {d}u
        \\#define QS_HINT_V2_B{d}_B_OFF           {d}u
        \\#define QS_HINT_V2_B{d}_K_SCALE_BITS    0x{x:0>8}u
        \\#define QS_HINT_V2_B{d}_K_SHIFT_BITS    0x{x:0>8}u
        \\
    , .{
        s.bits, s.group_size,
        s.bits, s.block_bytes,
        s.bits, s.mscales_block_bytes,
        s.bits, s.hi_plane_off,
        s.bits, s.step,
        s.bits, s.off,
        s.bits, s.offPair(),
        s.bits, s.n_scale,
        s.bits, s.n_shift,
        s.bits, s.b_off,
        s.bits, s.k_scale_bits,
        s.bits, s.k_shift_bits,
    });
}

/// Single-owner generated C++ header consumed by every HINT v2 GPU kernel (zero hand-edited copies).
pub const PORTABLE_HEADER: []const u8 =
    "// SPDX-License-Identifier: Apache-2.0\n" ++
    "// Generated from packages/groups/formats/hint_v2.zig (turbonax#301/#311 66db5817). Do not edit by hand.\n" ++
    "#ifndef QS_HINT_V2_PARAMS_H\n#define QS_HINT_V2_PARAMS_H\n\n" ++
    specMacros(HINT_V2_SPECS[0]) ++ "\n" ++
    specMacros(HINT_V2_SPECS[1]) ++ "\n" ++
    specMacros(HINT_V2_SPECS[2]) ++ "\n" ++
    specMacros(HINT_V2_SPECS[3]) ++ "\n" ++
    specMacros(HINT_V2_SPECS[4]) ++ "\n" ++
    kernel_abi.portableStructNamed(HintV2UnpackParams, "QsHintV2UnpackParams") ++
    "\n#endif\n";

test "hint_v2: exhaustive 30,848-pair SHA-256 parity vs Python formula_lut.py and round-trip packing" {
    var total_pairs: usize = 0;
    for (HINT_V2_SPECS) |spec| {
        const rows = spec.nRows();
        const levels = spec.nLevels();
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        for (0..rows) |r| {
            for (0..levels) |c| {
                const q = decodeLevelI8(spec, @intCast(r), @intCast(c));
                hasher.update(&.{@bitCast(q)});
                total_pairs += 1;
            }
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        const hex = std.fmt.bytesToHex(digest, .lower);
        try std.testing.expectEqualStrings(spec.table_sha256_hex, &hex);

        // Round-trip every (sel, code) through b256-plane packing + decodeBlock256ToI8.
        var codes_blk: [256]u8 = @splat(0);
        var packed_blk: [192]u8 = @splat(0);
        var mscales_blk: [20]u8 = @splat(0);
        var sels32: [32]u8 = @splat(0);
        var out_i8: [256]i8 = @splat(0);

        const g_sz: usize = spec.group_size;
        const n_groups: usize = 256 / g_sz;
        var pair_idx: usize = 0;
        const n_pairs = rows * levels;
        while (pair_idx < n_pairs) {
            @memset(&codes_blk, 0);
            @memset(&sels32, 0);
            @memset(&mscales_blk, 0);
            var expect_i8: [256]i8 = @splat(0);
            for (0..n_groups) |g| {
                const base_p = pair_idx + g * g_sz;
                const sel: u8 = @intCast((base_p / levels) % rows);
                if (spec.bits == 2) sels32[g] = sel else mscales_blk[g] = sel;
                for (0..g_sz) |j| {
                    const c: u8 = @intCast((base_p + j) % levels);
                    codes_blk[g * g_sz + j] = c;
                    expect_i8[g * g_sz + j] = decodeLevelI8(spec, sel, c);
                }
            }
            packBlock256Codes(spec, &codes_blk, packed_blk[0..spec.block_bytes]);
            if (spec.bits == 2) packBlock256MscalesG8M5(&sels32, mscales_blk[0..20]);
            decodeBlock256ToI8(spec, packed_blk[0..spec.block_bytes], mscales_blk[0..spec.mscales_block_bytes], &out_i8);
            try std.testing.expectEqualSlices(i8, &expect_i8, &out_i8);
            pair_idx += 256;
        }
    }
    try std.testing.expectEqual(@as(usize, 30_848), total_pairs);
}
