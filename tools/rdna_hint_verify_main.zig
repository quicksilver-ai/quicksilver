// SPDX-License-Identifier: Apache-2.0
//! Live Direct-ROCr HSA Hardware Parity & Speed Gate for AMD RDNA HINT2–8 Kernels
//! (`gfx1151` Strix Halo & `gfx1201` R9700).
//!
//! Zero `libamdhip64`, zero runtime JIT. Allocates real device VRAM via `qs.Context` (`.rdna4_hsa`)
//! so both parity and bandwidth/TFLOPs speed gates run on real local GDDR6 (R9700) / unified DRAM (Halo).

const std = @import("std");
const qs = @import("quicksilver");
const kg_fmt = @import("quickgroup_formats");
const hint_v2 = kg_fmt.hint_v2;
const op_contract = qs.op_contract;

const HintRoute = enum(u8) { rdna4 };
const HintVerifyArg = enum { out };
const HINT_ALL_KERNELS = [_][:0]const u8{
    "qs_fmt_hint_v2_unpack_b2_i8",             "qs_fmt_hint_v2_unpack_b3_i8",             "qs_fmt_hint_v2_unpack_b4_i8",
    "qs_fmt_hint_v2_unpack_b5_i8",             "qs_fmt_hint_v2_unpack_b6_i8",             "qs_fmt_hint_fwht256_f32",
    "qs_fmt_hint_fwht256_quant_i8",            "qs_fmt_hint_swiglu_fwht256_f32",          "qs_fmt_hint_swiglu_fwht256_quant_i8",
    "qs_rdna_hint_gemv_b4_f32",                "qs_rdna_hint_gemv_b5_f32",                "qs_rdna_hint_gemv_b6_f32",
    "qs_rdna_hint_gemv_b8_f32",                "qs_rdna_hint_moe_gu_b2_f32",              "qs_rdna_hint_moe_gu_b3_f32",
    "qs_rdna_hint_moe_gu_b4_f32",              "qs_rdna_hint_moe_gu_b5_f32",              "qs_rdna_hint_moe_gu_b6_f32",
    "qs_rdna_hint_moe_gu_b8_f32",              "qs_rdna_hint_moe_dn_b2_f32",              "qs_rdna_hint_moe_dn_b3_f32",
    "qs_rdna_hint_moe_dn_b4_f32",              "qs_rdna_hint_moe_dn_b5_f32",              "qs_rdna_hint_moe_dn_b6_f32",
    "qs_rdna_hint_moe_dn_b8_f32",              "qs_rdna_hint_gemm_wmma_b4_i8",            "qs_rdna_hint_gemm_wmma_b5_i8",
    "qs_rdna_hint_gemm_wmma_b6_i8",            "qs_rdna_hint_gemm_wmma_b8_i8",            "qs_rdna_hint_moe_gu_wmma_b2_i8_t32_k256",
    "qs_rdna_hint_moe_gu_wmma_b3_i8_t32_k256", "qs_rdna_hint_moe_gu_wmma_b4_i8_t32_k256", "qs_rdna_hint_moe_gu_wmma_b5_i8_t32_k256",
    "qs_rdna_hint_moe_gu_wmma_b6_i8_t32_k256", "qs_rdna_hint_moe_gu_wmma_b8_i8_t32_k256", "qs_rdna_hint_moe_dn_wmma_b2_i8_t32_k256",
    "qs_rdna_hint_moe_dn_wmma_b3_i8_t32_k256", "qs_rdna_hint_moe_dn_wmma_b4_i8_t32_k256", "qs_rdna_hint_moe_dn_wmma_b5_i8_t32_k256",
    "qs_rdna_hint_moe_dn_wmma_b6_i8_t32_k256", "qs_rdna_hint_moe_dn_wmma_b8_i8_t32_k256", "qs_rdna_hint_gemm_wmma_b4_i8_t128",
    "qs_rdna_hint_gemm_wmma_b5_i8_t128",       "qs_rdna_hint_gemm_wmma_b6_i8_t128",       "qs_rdna_hint_gemm_wmma_b8_i8_t128",
    "qs_rdna_hint_gemm_wmma_b4_i8_m128_k256",  "qs_rdna_hint_moe_gu_wmma_b2_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b3_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b5_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b6_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b8_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b2_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b3_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b4_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b5_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b6_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b8_i8_k256",     "qs_rdna_hint_moe_tiles",
    "qs_rdna_hint_moe_group_any",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_t64_n128_k256", "qs_rdna_hint_moe_gu_wmma_b3_i8_t64_n128_k256",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_t64_n128_k256", "qs_rdna_hint_moe_gu_wmma_b5_i8_t64_n128_k256",
    "qs_rdna_hint_moe_gu_wmma_b6_i8_t64_n128_k256", "qs_rdna_hint_moe_gu_wmma_b8_i8_t64_n128_k256",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_t64_n128_k256", "qs_rdna_hint_moe_dn_wmma_b3_i8_t64_n128_k256",
    "qs_rdna_hint_moe_dn_wmma_b4_i8_t64_n128_k256", "qs_rdna_hint_moe_dn_wmma_b5_i8_t64_n128_k256",
    "qs_rdna_hint_moe_dn_wmma_b6_i8_t64_n128_k256", "qs_rdna_hint_moe_dn_wmma_b8_i8_t64_n128_k256",
    "qs_fmt_hint_fwht256_f32_w4",              "qs_fmt_hint_fwht256_quant_i8_w4",          "qs_fmt_hint_swiglu_fwht256_quant_i8_w4",
    "qs_fmt_hint_scale_silu_fwht256_quant_i8", "qs_fmt_hint_gdn_norm_gate_fwht256_q8",     "qs_fmt_hint_hc_comb_norm_fwht256_q8",
    "qs_fmt_hint_inject_f32",                  "qs_fmt_hint_gemm_f32_tall",                "qs_fmt_hint_router_bf16_m4",
    "qs_fmt_hint_mtp_eh_add_f32",              "qs_fmt_hint_embed_bf16_idx_f32",
    "qs_rdna_hint_gemv_b8_m1_f32",
    "qs_rdna_hint_gemv_q8_b4_m1",              "qs_rdna_hint_gemv_q8_b5_m1",               "qs_rdna_hint_gemv_q8_b6_m1",
    "qs_rdna_hint_gemv_q8_b8_m1",              "qs_rdna_hint_gemv_q8_b4_f32",              "qs_rdna_hint_gemv_q8_b5_f32",
    "qs_rdna_hint_gemv_q8_b6_f32",             "qs_rdna_hint_gemv_q8_b8_f32",              "qs_rdna_hint_gemv_q8_b4_k64",
    "qs_rdna_hint_gemv_q8_b5_k64",             "qs_rdna_hint_gemv_q8_b6_k64",              "qs_rdna_hint_gemv_q8_b8_k64",
    "qs_rdna_hint_hc_up_mix_b4_i8",            "qs_rdna_hint_hc_up_mix_b5_i8",             "qs_rdna_hint_hc_up_mix_b6_i8",
    "qs_rdna_hint_hc_up_mix_b8_i8",            "qs_rdna_hint_hc_up_mix_q8_b4_m1",          "qs_rdna_hint_hc_up_mix_q8_b5_m1",
    "qs_rdna_hint_hc_up_mix_q8_b6_m1",         "qs_rdna_hint_hc_up_mix_q8_b8_m1",          "qs_rdna_hint_hc_up_mix_q8_b4_m4",
    "qs_rdna_hint_hc_up_mix_q8_b5_m4",         "qs_rdna_hint_hc_up_mix_q8_b6_m4",          "qs_rdna_hint_hc_up_mix_q8_b8_m4",
    "qs_rdna_hint_hc_up_mix_q8_b4_f32",        "qs_rdna_hint_hc_up_mix_q8_b5_f32",         "qs_rdna_hint_hc_up_mix_q8_b6_f32",
    "qs_rdna_hint_hc_up_mix_q8_b8_f32",
    "qs_rdna_hint_pack_lmh_s4",                "qs_rdna_hint_lmh_draft_s4_m1",
    "qs_rdna_hint_moe_gu_q8_b2_w1",            "qs_rdna_hint_moe_gu_q8_b3_w1",             "qs_rdna_hint_moe_gu_q8_b4_w1",
    "qs_rdna_hint_moe_gu_q8_b5_w1",            "qs_rdna_hint_moe_gu_q8_b6_w1",             "qs_rdna_hint_moe_gu_q8_b8_w1",
    "qs_rdna_hint_moe_gu_q8_b2_k64",           "qs_rdna_hint_moe_gu_q8_b3_k64",            "qs_rdna_hint_moe_gu_q8_b4_k64",
    "qs_rdna_hint_moe_gu_q8_b5_k64",           "qs_rdna_hint_moe_gu_q8_b6_k64",            "qs_rdna_hint_moe_gu_q8_b8_k64",
    "qs_rdna_hint_moe_gu_dedup_q8_b2_k32",     "qs_rdna_hint_moe_gu_dedup_q8_b3_k32",      "qs_rdna_hint_moe_gu_dedup_q8_b4_k32",
    "qs_rdna_hint_moe_gu_dedup_q8_b5_k32",     "qs_rdna_hint_moe_gu_dedup_q8_b6_k32",      "qs_rdna_hint_moe_gu_dedup_q8_b8_k32",
    "qs_rdna_hint_moe_dn_q8_b2_w1",            "qs_rdna_hint_moe_dn_q8_b3_w1",             "qs_rdna_hint_moe_dn_q8_b4_w1",
    "qs_rdna_hint_moe_dn_q8_b5_w1",            "qs_rdna_hint_moe_dn_q8_b6_w1",             "qs_rdna_hint_moe_dn_q8_b8_w1",
    "qs_rdna_hint_moe_dn_dedup_q8_b2_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b3_k32",      "qs_rdna_hint_moe_dn_dedup_q8_b4_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b5_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b6_k32",      "qs_rdna_hint_moe_dn_dedup_q8_b8_k32",
    "pf_gdn_scan_hf",                          "k_delta128_cb_hf",                         "k_delta128_b4_fast_hf",
};
const HINT_VERIFY_CONTRACT: op_contract.OpContract(HintVerifyArg, HintRoute, void, void) = .{
    .args = .init(.{
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = .exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint8),
            .dtype_as = null,
            .layout = .init(.{ .rdna4 = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
            .align_bytes = 1,
        },
    }),
    .index = .init(.{ .rdna4 = .{ .width = .u32, .counts = .elements } }),
    .kernels = .init(.{ .rdna4 = &HINT_ALL_KERNELS }),
    .dims = struct {
        fn ok(_: *const op_contract.Facts(HintVerifyArg), _: void) op_contract.Error!op_contract.Need(HintVerifyArg, void) {
            return .{
                .dims = {},
                .elems = .init(.{ .out = 1 }),
            };
        }
    }.ok,
};

fn validateHintTicket(arena_cap: u64) !op_contract.DispatchTicket {
    var shape: [op_contract.MAX_DIMS]i32 = @splat(0);
    var strides: [op_contract.MAX_DIMS]i64 = @splat(0);
    shape[0] = @intCast(@min(arena_cap, @as(u64, std.math.maxInt(i32))));
    strides[0] = 1;
    var facts: op_contract.Facts(HintVerifyArg) = .initFill(null);
    facts.set(.out, .{
        .dtype = .uint8,
        .ndim = 1,
        .shape = shape,
        .strides = strides,
        .buffer_id = 1,
        .byte_offset = 0,
    });
    const val = try op_contract.validate(&HINT_VERIFY_CONTRACT, .rdna4, &facts, {});
    return val.ticket();
}

const GUARD_BYTES: usize = 256;
const GUARD_BYTE: u8 = 0xA5;

const QsHintRotParams = extern struct {
    M: u32,
    K: u32,
    x_row_stride: u32,
    y_row_stride: u32,
};

const QsRdnaHintGemvParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    x_stride: u32,
    y_stride: u32,
    y_col_off: u32,
};

const QsRdnaHintMoeDecParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    top_k: u32,
    x_stride: u32,
    y_stride: u32,
};

const QsRdnaHintWmmaParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    y_stride: u32,
    y_col_off: u32,
    _pad: u32 = 0,
};

const QsRdnaHintMoeWmmaParams = extern struct {
    N: u32,
    K: u32,
    max_tiles: u32,
    _pad: u32 = 0,
};

const QsRdnaHintMoeTilesParams = extern struct {
    n_experts: u32,
    bm: u32,
    max_tiles: u32,
    _pad: u32 = 0,
};

/// Output tile of a dense WMMA kernel: `bm` rows by `bn` columns.
const DenseTile = struct {
    suffix: []const u8,
    bm: usize,
    bn: usize,
    /// The one width that has this tile; null for all widths.
    only_bits: ?u8 = null,

    fn has(self: DenseTile, bits: u8) bool {
        return self.only_bits == null or self.only_bits.? == bits;
    }

    fn groups(self: DenseTile, M: usize, N: usize) u32 {
        return @intCast(((N + self.bn - 1) / self.bn) * ((M + self.bm - 1) / self.bm));
    }

    fn threads(self: DenseTile) u32 {
        return @intCast(self.bm * self.bn / 32);
    }
};
const DENSE_TILES = [_]DenseTile{
    .{ .suffix = "", .bm = 64, .bn = 64 },
    .{ .suffix = "_t128", .bm = 128, .bn = 128 },
    .{ .suffix = "_m128_k256", .bm = 128, .bn = 64, .only_bits = 4 },
};

/// Tile of a grouped MoE WMMA kernel: `bm` rows by `bn` columns, `threads` threads.
const MoeTile = struct {
    suffix: []const u8,
    bm: usize,
    bn: usize,
    threads: u32 = 128,

    /// Most tiles that `n_slots` rows in `n_experts` groups can need.
    fn maxTiles(self: MoeTile, n_experts: usize, n_slots: usize) usize {
        return n_experts + n_slots / self.bm;
    }

    fn groups(self: MoeTile, max_tiles: usize, N: usize) u32 {
        return @intCast(max_tiles * ((N + self.bn - 1) / self.bn));
    }
};
const MOE_TILES = [_]MoeTile{
    .{ .suffix = "_k256", .bm = 16, .bn = 64, .threads = 128 },
    .{ .suffix = "_t32_k256", .bm = 32, .bn = 64, .threads = 128 },
    .{ .suffix = "_t64_n128_k256", .bm = 64, .bn = 128, .threads = 256 },
};

fn splitmix64Sign(k: u64) f32 {
    var z = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

fn fwht256CpuRef(row: []const f32, out: []f32) void {
    std.debug.assert(row.len == 256 and out.len == 256);
    var v: [256]f32 = undefined;
    for (0..256) |i| v[i] = row[i] * splitmix64Sign(@intCast(i));
    var bit: usize = 1;
    while (bit < 256) : (bit <<= 1) {
        for (0..256) |i| {
            if ((i & bit) == 0) {
                const a = v[i];
                const b = v[i + bit];
                v[i] = a + b;
                v[i + bit] = a - b;
            }
        }
    }
    for (0..256) |i| out[i] = v[i] * 0.0625;
}

fn rintRneF32(x: f32) f32 {
    const r = @round(x);
    if (@abs(x - r) == 0.5) {
        const ri: i32 = @intFromFloat(r);
        if ((ri & 1) != 0) return if (r > 0.0) r - 1.0 else r + 1.0;
    }
    return r;
}

fn fwht256QuantCpuRef(row_in: []const f32, k_base: usize, out_q: []i8) f32 {
    var v: [256]f32 = undefined;
    var nonfinite = false;
    for (0..256) |i| {
        if (!std.math.isFinite(row_in[i])) nonfinite = true;
        v[i] = row_in[i] * splitmix64Sign(@intCast(k_base + i));
    }
    var bit: usize = 1;
    while (bit < 256) : (bit <<= 1) {
        for (0..256) |i| {
            if ((i & bit) == 0) {
                const a = v[i];
                const b = v[i + bit];
                v[i] = a + b;
                v[i + bit] = a - b;
            }
        }
    }
    var amax: f32 = 0.0;
    for (0..256) |i| {
        v[i] *= 0.0625;
        const av = @abs(v[i]);
        if (av > amax) amax = av;
    }
    const sv: f32 = if (nonfinite) @bitCast(@as(u32, 0x7fc00000)) else @max(amax / 127.0, 1.0e-20);
    const inv: f32 = 1.0 / sv;
    for (0..256) |i| {
        const s = v[i] * inv;
        const clamped = if (s > 127.0) @as(f32, 127.0) else if (s < -127.0) @as(f32, -127.0) else s;
        out_q[i] = @intFromFloat(rintRneF32(clamped));
    }
    return sv;
}

/// Exact CPU reference matching `qs_rdna_hint_gemv.qk.hpp`'s 16-lane `dot16_4x4_f32` + `reduce16_f32`.
fn gemvRowCpuRef(x_rot: []const f32, w_i8_row: []const i8, ws_row: []const f32, K: usize) f32 {
    const n_blk = K / 256;
    var lane_acc: [16]f32 = @splat(0.0);
    for (0..n_blk) |g| {
        const ws = ws_row[g];
        for (0..16) |lk| {
            const base = g * 256 + lk * 16;
            var d0: f32 = 0.0;
            var d1: f32 = 0.0;
            var d2: f32 = 0.0;
            var d3: f32 = 0.0;
            for (0..4) |j| {
                d0 = @mulAdd(f32, @as(f32, @floatFromInt(w_i8_row[base + 0 + j])), x_rot[base + 0 + j], d0);
                d1 = @mulAdd(f32, @as(f32, @floatFromInt(w_i8_row[base + 4 + j])), x_rot[base + 4 + j], d1);
                d2 = @mulAdd(f32, @as(f32, @floatFromInt(w_i8_row[base + 8 + j])), x_rot[base + 8 + j], d2);
                d3 = @mulAdd(f32, @as(f32, @floatFromInt(w_i8_row[base + 12 + j])), x_rot[base + 12 + j], d3);
            }
            const part = (d0 + d1) + (d2 + d3);
            lane_acc[lk] = @mulAdd(f32, part, ws, lane_acc[lk]);
        }
    }
    // Exact butterfly XOR masks 1, 2, 4, 8:
    var tmp = lane_acc;
    inline for ([_]usize{ 1, 2, 4, 8 }) |mask| {
        var next: [16]f32 = undefined;
        for (0..16) |lk| next[lk] = tmp[lk] + tmp[lk ^ mask];
        tmp = next;
    }
    return tmp[0];
}

/// Exact CPU reference for `I8-H256-B256F` (`hint8.md` exact int32 block dot + `p_g = xs*ws` + `fma`).
fn wmmaI8RowCpuRef(x_q: []const i8, x_s: []const f32, w_i8: []const i8, w_s: []const f32, K: usize) f32 {
    const n_blk = K / 256;
    var acc: f32 = 0.0;
    for (0..n_blk) |g| {
        var cg: i32 = 0;
        const base = g * 256;
        for (0..256) |k| {
            cg += @as(i32, x_q[base + k]) * @as(i32, w_i8[base + k]);
        }
        const pg: f32 = x_s[g] * w_s[g];
        acc = @mulAdd(f32, @as(f32, @floatFromInt(cg)), pg, acc);
    }
    return acc;
}

fn checkGuard(buf: []const u8, valid_len: usize, label: []const u8) !void {
    for (buf[valid_len..], 0..) |b, i| {
        if (b != GUARD_BYTE) {
            std.debug.print("FAIL guard overwrite in {s} at +{d}: got 0x{x:0>2}\n", .{ label, i, b });
            return error.GuardCorrupted;
        }
    }
}

fn expectF32BitsEq(got: []const f32, want: []const f32, label: []const u8) !void {
    if (got.len != want.len) return error.LengthMismatch;
    var bad: usize = 0;
    for (got, want, 0..) |g, w, i| {
        const gb: u32 = @bitCast(g);
        const wb: u32 = @bitCast(w);
        if (gb != wb) {
            if (bad < 5) {
                std.debug.print("FAIL {s}[{d}]: got={d} (0x{x:0>8}) want={d} (0x{x:0>8})\n", .{ label, i, g, gb, w, wb });
            }
            bad += 1;
        }
    }
    if (bad > 0) {
        std.debug.print("FAIL {s}: {d}/{d} bit mismatches\n", .{ label, bad, got.len });
        return error.ParityMismatch;
    }
}

/// `expectF32BitsEq`, except that a NaN may have any payload.
fn expectF32BitsEqOrNan(got: []f32, want: []const f32, label: []const u8) !void {
    if (got.len != want.len) return error.LengthMismatch;
    for (got, want) |*g, w| {
        if (std.math.isNan(g.*) and std.math.isNan(w)) g.* = w;
    }
    try expectF32BitsEq(got, want, label);
}

const PackedWeight = struct {
    codes: []u8,
    mscales: []u8,
    decoded_i8: []i8,

    fn deinit(self: PackedWeight, alloc: std.mem.Allocator) void {
        alloc.free(self.codes);
        alloc.free(self.mscales);
        alloc.free(self.decoded_i8);
    }
};

fn buildRandomPackedWeight(alloc: std.mem.Allocator, bits: u8, rows: usize, K: usize, seed: u64) !PackedWeight {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const n_blk = K / 256;

    if (bits == 8) {
        const codes = try alloc.alloc(u8, rows * K);
        const mscales = try alloc.alloc(u8, 64);
        @memset(mscales, 0);
        const dec = try alloc.alloc(i8, rows * K);
        for (0..rows * K) |i| {
            const v: i8 = @intCast(rng.intRangeAtMost(i32, -127, 127));
            dec[i] = v;
            codes[i] = @bitCast(v);
        }
        return .{ .codes = codes, .mscales = mscales, .decoded_i8 = dec };
    }

    const spec = hint_v2.specForBits(bits).?;
    const codes = try alloc.alloc(u8, rows * n_blk * spec.block_bytes);
    const mscales = try alloc.alloc(u8, rows * n_blk * spec.mscales_block_bytes);
    const dec = try alloc.alloc(i8, rows * K);

    var raw_codes: [256]u8 = undefined;
    var sels32: [32]u8 = undefined;
    const max_code: u8 = @intCast(spec.nLevels() - 1);
    const max_sel: u8 = @intCast(spec.nRows() - 1);

    for (0..rows) |r| {
        for (0..n_blk) |g| {
            for (0..256) |k| raw_codes[k] = rng.intRangeAtMost(u8, 0, max_code);
            const c_off = (r * n_blk + g) * spec.block_bytes;
            const m_off = (r * n_blk + g) * spec.mscales_block_bytes;
            hint_v2.packBlock256Codes(spec, &raw_codes, codes[c_off .. c_off + spec.block_bytes]);
            if (bits == 2) {
                for (0..32) |s| sels32[s] = rng.intRangeAtMost(u8, 0, max_sel);
                hint_v2.packBlock256MscalesG8M5(&sels32, mscales[m_off .. m_off + 20][0..20]);
            } else {
                for (0..16) |s| mscales[m_off + s] = rng.intRangeAtMost(u8, 0, max_sel);
            }
            hint_v2.decodeBlock256ToI8(
                spec,
                codes[c_off .. c_off + spec.block_bytes],
                mscales[m_off .. m_off + spec.mscales_block_bytes],
                dec[(r * K + g * 256)..][0..256],
            );
        }
    }
    return .{ .codes = codes, .mscales = mscales, .decoded_i8 = dec };
}

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

const ArenaBump = struct {
    arena: *qs.Arena,
    cap: usize,
    cur: usize = 0,

    fn alloc(self: *ArenaBump, bytes: usize) !usize {
        const off = alignUp(self.cur, 256);
        if (off + bytes > self.cap) return error.OutOfArena;
        self.cur = off + bytes;
        return off;
    }

    fn upload(self: *ArenaBump, queue: qs.Queue, data: []const u8) !usize {
        const off = try self.alloc(@max(data.len, 64));
        if (data.len > 0) try self.arena.buf.copyFromHost(queue, off, data);
        return off;
    }

    fn allocGuarded(self: *ArenaBump, queue: qs.Queue, alloc_host: std.mem.Allocator, valid_bytes: usize) !usize {
        const total = valid_bytes + GUARD_BYTES;
        const off = try self.alloc(total);
        const init_buf = try alloc_host.alloc(u8, total);
        defer alloc_host.free(init_buf);
        @memset(init_buf, GUARD_BYTE);
        try self.arena.buf.copyFromHost(queue, off, init_buf);
        return off;
    }

    fn reset(self: *ArenaBump) void {
        self.cur = 0;
    }
};

fn testUnpackAll30848(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    hsaco: []const u8,
    bump: *ArenaBump,
) !void {
    const names = [_][:0]const u8{
        "qs_fmt_hint_v2_unpack_b2_i8",
        "qs_fmt_hint_v2_unpack_b3_i8",
        "qs_fmt_hint_v2_unpack_b4_i8",
        "qs_fmt_hint_v2_unpack_b5_i8",
        "qs_fmt_hint_v2_unpack_b6_i8",
    };
    var total_pairs: usize = 0;
    for (hint_v2.HINT_V2_SPECS, names) |spec, kname| {
        bump.reset();
        var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
        defer pso.deinit();

        const rows = spec.nRows();
        const levels = spec.nLevels();
        const n_pairs = rows * levels;
        const g_sz: usize = spec.group_size;
        const n_groups_per_blk: usize = 256 / g_sz;
        // Each row needs ceil(levels / g_sz) groups so every (row, code) pair has its own group selector.
        const groups_per_row: usize = (levels + g_sz - 1) / g_sz;
        const total_groups: usize = rows * groups_per_row;
        const n_blks: u32 = @intCast((total_groups + n_groups_per_blk - 1) / n_groups_per_blk);

        const packed_codes = try alloc.alloc(u8, n_blks * spec.block_bytes);
        defer alloc.free(packed_codes);
        const packed_ms = try alloc.alloc(u8, n_blks * spec.mscales_block_bytes);
        defer alloc.free(packed_ms);
        const want_i8 = try alloc.alloc(i8, n_blks * 256);
        defer alloc.free(want_i8);

        var codes_blk: [256]u8 = undefined;
        var sels32: [32]u8 = undefined;

        for (0..n_blks) |bi| {
            @memset(&codes_blk, 0);
            @memset(&sels32, 0);
            const m_off = bi * spec.mscales_block_bytes;
            @memset(packed_ms[m_off .. m_off + spec.mscales_block_bytes], 0);
            for (0..n_groups_per_blk) |g| {
                const flat_g = bi * n_groups_per_blk + g;
                const row: u8 = @intCast(@min(flat_g / groups_per_row, rows - 1));
                const chunk: usize = flat_g % groups_per_row;
                if (spec.bits == 2) sels32[g] = row else packed_ms[m_off + g] = row;
                for (0..g_sz) |j| {
                    const c: u8 = @intCast((chunk * g_sz + j) % levels);
                    codes_blk[g * g_sz + j] = c;
                    want_i8[bi * 256 + g * g_sz + j] = hint_v2.decodeLevelI8(spec, row, c);
                }
            }
            const c_off = bi * spec.block_bytes;
            hint_v2.packBlock256Codes(spec, &codes_blk, packed_codes[c_off .. c_off + spec.block_bytes]);
            if (spec.bits == 2) hint_v2.packBlock256MscalesG8M5(&sels32, packed_ms[m_off .. m_off + 20][0..20]);
        }

        const d_c = try bump.upload(ctx.queue, packed_codes);
        const d_m = try bump.upload(ctx.queue, packed_ms);
        const out_bytes = @as(usize, n_blks) * 256;
        const d_o = try bump.allocGuarded(ctx.queue, alloc, out_bytes);

        const params: hint_v2.HintV2UnpackParams = .{ .num_blocks = n_blks };
        const geo = kg_fmt.launchGeometryHintV2Unpack(n_blks);

        const ticket = try validateHintTicket(bump.cap);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, pso);
        try enc.setBuffer(bump.arena.buf.raw, d_c, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_m, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_o, 2);
        try enc.setBytes(@ptrCast(&params), @sizeOf(@TypeOf(params)), 3);
        try enc.launchThreadgroups(ticket, .{ geo.grid_x, 1, 1 }, .{ geo.tg_x, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_all = try alloc.alloc(u8, out_bytes + GUARD_BYTES);
        defer alloc.free(got_all);
        try bump.arena.buf.copyToHost(ctx.queue, got_all, d_o);
        try checkGuard(got_all, out_bytes, kname);

        const got_i8: []const i8 = @ptrCast(got_all[0..out_bytes]);
        var diffs: usize = 0;
        for (got_i8, want_i8, 0..) |g, w, i| {
            if (g != w) {
                if (diffs < 5) std.debug.print("FAIL {s}[{d}]: got={d} want={d}\n", .{ kname, i, g, w });
                diffs += 1;
            }
        }
        if (diffs > 0) return error.ParityMismatch;

        // Extract exact [rows, levels] table from GPU output and verify SHA-256 against Python formula_lut.py!
        const gpu_table = try alloc.alloc(u8, n_pairs);
        defer alloc.free(gpu_table);
        for (0..rows) |r| {
            for (0..levels) |c| {
                const flat_g = r * groups_per_row + (c / g_sz);
                const idx = flat_g * g_sz + (c % g_sz);
                gpu_table[r * levels + c] = got_all[idx];
            }
        }
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(gpu_table, &digest, .{});
        const hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &hex, spec.table_sha256_hex)) {
            std.debug.print("FAIL {s} sha256: got={s} want={s}\n", .{ kname, hex, spec.table_sha256_hex });
            return error.Sha256Mismatch;
        }
        total_pairs += n_pairs;
        std.debug.print("  PASS {s}: {d}/{d} pairs 0-ULP + sha256={s}\n", .{ kname, n_pairs, n_pairs, hex });
    }
    if (total_pairs != 30_848) return error.CountMismatch;
    std.debug.print("PASS [1/6] ALL 30,848 HINT2-6 v2 pairs bit-exact on GPU!\n", .{});
}

fn testRotAndQuant(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    bump.reset();
    var p_rot = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_fwht256_f32", .fast);
    defer p_rot.deinit();
    var p_q = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_fwht256_quant_i8", .fast);
    defer p_q.deinit();

    const M: usize = 5; // row0=normal, row1=canceling, row2=-0.0, row3=NaN, row4=tiny
    const K: usize = 512;
    const n_blk = K / 256;
    const x = try alloc.alloc(f32, M * K);
    defer alloc.free(x);
    var prng = std.Random.DefaultPrng.init(0x12345);
    for (0..K) |k| x[k] = (prng.random().float(f32) - 0.5) * 4.0;
    // Row 1: canceling second half = -first half
    for (0..256) |k| {
        x[1 * K + k] = @as(f32, @floatFromInt(@as(i32, @intCast(k)) - 128)) * 0.25;
        x[1 * K + 256 + k] = -x[1 * K + k];
    }
    // Row 2: all -0.0
    for (0..K) |k| x[2 * K + k] = @bitCast(@as(u32, 0x8000_0000));
    // Row 3: NaN at lane 17 of block 0, finite block 1
    for (0..K) |k| x[3 * K + k] = 1.0;
    x[3 * K + 17] = std.math.nan(f32);
    // Row 4: tiny values below 1e-20 floor
    for (0..K) |k| x[4 * K + k] = 1.0e-30;

    const want_q = try alloc.alloc(i8, M * K);
    defer alloc.free(want_q);
    const want_s = try alloc.alloc(f32, M * n_blk);
    defer alloc.free(want_s);
    for (0..M) |m| {
        for (0..n_blk) |g| {
            want_s[m * n_blk + g] = fwht256QuantCpuRef(
                x[m * K + g * 256 ..][0..256],
                g * 256,
                want_q[m * K + g * 256 ..][0..256],
            );
        }
    }

    const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
    const d_q = try bump.allocGuarded(ctx.queue, alloc, M * K);
    const d_s = try bump.allocGuarded(ctx.queue, alloc, M * n_blk * 4);
    const params: QsHintRotParams = .{ .M = M, .K = K, .x_row_stride = K, .y_row_stride = K };

    const ticket = try validateHintTicket(bump.cap);
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(ticket, p_q);
    try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
    try enc.setBuffer(bump.arena.buf.raw, d_q, 1);
    try enc.setBuffer(bump.arena.buf.raw, d_s, 2);
    try enc.setBytes(@ptrCast(&params), @sizeOf(QsHintRotParams), 3);
    try enc.launchThreadgroups(ticket, .{ @intCast(M * n_blk), 1, 1 }, .{ 32, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    const got_q_all = try alloc.alloc(u8, M * K + GUARD_BYTES);
    defer alloc.free(got_q_all);
    try bump.arena.buf.copyToHost(ctx.queue, got_q_all, d_q);
    try checkGuard(got_q_all, M * K, "fwht256_quant_q");

    const got_s_all = try alloc.alloc(u8, M * n_blk * 4 + GUARD_BYTES);
    defer alloc.free(got_s_all);
    try bump.arena.buf.copyToHost(ctx.queue, got_s_all, d_s);
    try checkGuard(got_s_all, M * n_blk * 4, "fwht256_quant_s");

    const got_s: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(got_s_all[0 .. M * n_blk * 4])));
    try expectF32BitsEq(got_s, want_s, "fwht256_quant_scales");
    if (!std.math.isNan(got_s[3 * n_blk + 0])) return error.NanScaleLost;

    const got_q: []const i8 = @ptrCast(got_q_all[0 .. M * K]);
    for (0..M) |m| {
        if (m == 3) continue; // NaN block codes undefined; scale qNaN already checked
        for (0..K) |k| {
            if (got_q[m * K + k] != want_q[m * K + k]) {
                std.debug.print("FAIL fwht256_quant q[{d},{d}]: got={d} want={d}\n", .{ m, k, got_q[m * K + k], want_q[m * K + k] });
                return error.ParityMismatch;
            }
        }
    }
    std.debug.print("PASS [2/6] FWHT-256 + B256F quantizer (normal, cancel, -0.0, NaN->qNaN, floor) 0-ULP!\n", .{});
}

fn testGemvAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const widths = [_]u8{ 4, 5, 6, 8 };
    const k_names = [_][:0]const u8{
        "qs_rdna_hint_gemv_b4_f32",
        "qs_rdna_hint_gemv_b5_f32",
        "qs_rdna_hint_gemv_b6_f32",
        "qs_rdna_hint_gemv_b8_f32",
    };
    const shapes = [_]struct { N: usize, K: usize }{
        .{ .N = 17, .K = 256 }, // odd N + K=256 (1-D scales [N])
        .{ .N = 131, .K = 2048 }, // non-multiple-of-8 N + full Qwen4 K
    };
    const ms = [_]usize{ 1, 3, 8, 9, 16 };

    for (widths, k_names) |bits, kname| {
        var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
        defer pso.deinit();

        for (shapes) |sh| {
            const N = sh.N;
            const K = sh.K;
            const n_blk = K / 256;
            const pw = try buildRandomPackedWeight(alloc, bits, N, K, 0x9900 + @as(u64, bits) * 31 + N);
            defer pw.deinit(alloc);

            var prng = std.Random.DefaultPrng.init(0x7700 + @as(u64, bits));
            const ws = try alloc.alloc(f32, n_blk * N);
            defer alloc.free(ws);
            for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.08;

            const x_max = try alloc.alloc(f32, 16 * K);
            defer alloc.free(x_max);
            for (0..16) |m| {
                for (0..K) |k| {
                    if (m == 1 and k >= K / 2) {
                        x_max[m * K + k] = -x_max[m * K + k - K / 2]; // canceling
                    } else if (m == 2) {
                        x_max[m * K + k] = @bitCast(@as(u32, 0x8000_0000)); // all -0.0
                    } else {
                        x_max[m * K + k] = (prng.random().float(f32) - 0.5) * 2.0;
                    }
                }
            }

            // Reference per row + M=1 invariance anchor
            const want_all = try alloc.alloc(f32, 16 * N);
            defer alloc.free(want_all);
            const ws_row_tmp = try alloc.alloc(f32, n_blk);
            defer alloc.free(ws_row_tmp);
            for (0..N) |n| {
                for (0..n_blk) |g| ws_row_tmp[g] = ws[g * N + n];
                for (0..16) |m| {
                    want_all[m * N + n] = gemvRowCpuRef(x_max[m * K ..][0..K], pw.decoded_i8[n * K ..][0..K], ws_row_tmp, K);
                }
            }

            var row0_m1: ?[]f32 = null;
            defer if (row0_m1) |r| alloc.free(r);

            for (ms) |M| {
                bump.reset();
                const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x_max[0 .. M * K]));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_y = try bump.allocGuarded(ctx.queue, alloc, M * N * 4);

                const params: QsRdnaHintGemvParams = .{
                    .M = @intCast(M),
                    .N = @intCast(N),
                    .K = @intCast(K),
                    .x_stride = @intCast(K),
                    .y_stride = @intCast(N),
                    .y_col_off = 0,
                };
                const ticket = try validateHintTicket(bump.cap);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_wq, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wm, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_ws, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_y, 4);
                try enc.setBytes(@ptrCast(&params), @sizeOf(QsRdnaHintGemvParams), 5);
                try enc.launchThreadgroups(ticket, .{ @intCast((N + 7) / 8), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();

                const got_bytes = try alloc.alloc(u8, M * N * 4 + GUARD_BYTES);
                defer alloc.free(got_bytes);
                try bump.arena.buf.copyToHost(ctx.queue, got_bytes, d_y);
                try checkGuard(got_bytes, M * N * 4, kname);
                const got_f32: []const f32 = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(got_bytes[0 .. M * N * 4])));
                try expectF32BitsEq(got_f32, want_all[0 .. M * N], kname);
                if (M == 1) {
                    row0_m1 = try alloc.dupe(f32, got_f32[0..N]);
                } else {
                    try expectF32BitsEq(got_f32[0..N], row0_m1.?, "gemv_row_invariance");
                }
            }
        }
        std.debug.print("  PASS {s}: M in {{1,3,8,9,16}}, K in {{256,2048}}, odd N, 0-ULP + row-invariant!\n", .{kname});
    }
    std.debug.print("PASS [3/6] ALL dense GEMV widths (HINT4/5/6/8) 0-ULP & row-invariant!\n", .{});
}

fn testMoeDecAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const widths = [_]u8{ 2, 3, 4, 5, 6, 8 };
    const gu_names = [_][:0]const u8{
        "qs_rdna_hint_moe_gu_b2_f32", "qs_rdna_hint_moe_gu_b3_f32", "qs_rdna_hint_moe_gu_b4_f32",
        "qs_rdna_hint_moe_gu_b5_f32", "qs_rdna_hint_moe_gu_b6_f32", "qs_rdna_hint_moe_gu_b8_f32",
    };
    const dn_names = [_][:0]const u8{
        "qs_rdna_hint_moe_dn_b2_f32", "qs_rdna_hint_moe_dn_b3_f32", "qs_rdna_hint_moe_dn_b4_f32",
        "qs_rdna_hint_moe_dn_b5_f32", "qs_rdna_hint_moe_dn_b6_f32", "qs_rdna_hint_moe_dn_b8_f32",
    };
    const E: usize = 12;
    const top_k: usize = 8;
    const N: usize = 67; // odd tail
    const K: usize = 512;
    const n_blk = K / 256;

    for (widths, gu_names, dn_names) |bits, gun, dnn| {
        var p_gu = try ctx.dev.compileKernel(.hsaco, hsaco, gun, .fast);
        defer p_gu.deinit();
        var p_dn = try ctx.dev.compileKernel(.hsaco, hsaco, dnn, .fast);
        defer p_dn.deinit();

        const pw = try buildRandomPackedWeight(alloc, bits, E * N, K, 0x3300 + @as(u64, bits));
        defer pw.deinit(alloc);
        var prng = std.Random.DefaultPrng.init(0x4400 + @as(u64, bits));
        const ws = try alloc.alloc(f32, E * N * n_blk);
        defer alloc.free(ws);
        for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

        const M: usize = 4;
        const x = try alloc.alloc(f32, M * top_k * K);
        defer alloc.free(x);
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;

        const topk_ids = try alloc.alloc(u32, M * top_k);
        defer alloc.free(topk_ids);
        const topk_w = try alloc.alloc(f32, M * top_k);
        defer alloc.free(topk_w);
        for (0..M * top_k) |i| {
            topk_ids[i] = @intCast((i * 5 + 3) % E);
            topk_w[i] = 0.05 + 0.02 * @as(f32, @floatFromInt(i % 8));
        }

        // GU test
        {
            bump.reset();
            const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x[0 .. M * K]));
            const d_ids = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_ids));
            const d_wq = try bump.upload(ctx.queue, pw.codes);
            const d_wm = try bump.upload(ctx.queue, pw.mscales);
            const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
            const d_y = try bump.allocGuarded(ctx.queue, alloc, M * top_k * N * 4);
            const params: QsRdnaHintMoeDecParams = .{ .M = M, .N = N, .K = K, .top_k = top_k, .x_stride = K, .y_stride = N };
            const gx: u32 = @intCast(((N + 7) / 8) * M * top_k);

            const ticket = try validateHintTicket(bump.cap);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_gu);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_ids, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 5);
            try enc.setBytes(@ptrCast(&params), @sizeOf(QsRdnaHintMoeDecParams), 6);
            try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const want = try alloc.alloc(f32, M * top_k * N);
            defer alloc.free(want);
            for (0..M) |m| {
                for (0..top_k) |s| {
                    const e = topk_ids[m * top_k + s];
                    for (0..N) |n| {
                        const r_idx = @as(usize, e) * N + n;
                        want[(m * top_k + s) * N + n] = gemvRowCpuRef(x[m * K ..][0..K], pw.decoded_i8[r_idx * K ..][0..K], ws[r_idx * n_blk ..][0..n_blk], K);
                    }
                }
            }
            const got_b = try alloc.alloc(u8, M * top_k * N * 4 + GUARD_BYTES);
            defer alloc.free(got_b);
            try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
            try checkGuard(got_b, M * top_k * N * 4, gun);
            try expectF32BitsEq(std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(got_b[0 .. M * top_k * N * 4]))), want, gun);
        }

        // DN test
        {
            bump.reset();
            const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
            const d_ids = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_ids));
            const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_w));
            const d_wq = try bump.upload(ctx.queue, pw.codes);
            const d_wm = try bump.upload(ctx.queue, pw.mscales);
            const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
            const d_y = try bump.allocGuarded(ctx.queue, alloc, M * N * 4);
            const params: QsRdnaHintMoeDecParams = .{ .M = M, .N = N, .K = K, .top_k = top_k, .x_stride = K, .y_stride = N };
            const gx: u32 = @intCast(((N + 7) / 8) * M);

            const ticket = try validateHintTicket(bump.cap);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_dn);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_ids, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_w, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_wq, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_wm, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_ws, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 6);
            try enc.setBytes(@ptrCast(&params), @sizeOf(QsRdnaHintMoeDecParams), 7);
            try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const want = try alloc.alloc(f32, M * N);
            defer alloc.free(want);
            for (0..M) |m| {
                for (0..N) |n| {
                    var comb: f32 = 0.0;
                    for (0..top_k) |s| {
                        const slot = m * top_k + s;
                        const e = topk_ids[slot];
                        const r_idx = @as(usize, e) * N + n;
                        const y_e = gemvRowCpuRef(x[slot * K ..][0..K], pw.decoded_i8[r_idx * K ..][0..K], ws[r_idx * n_blk ..][0..n_blk], K);
                        comb = @mulAdd(f32, y_e, topk_w[slot], comb);
                    }
                    want[m * N + n] = comb;
                }
            }
            const got_b = try alloc.alloc(u8, M * N * 4 + GUARD_BYTES);
            defer alloc.free(got_b);
            try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
            try checkGuard(got_b, M * N * 4, dnn);
            try expectF32BitsEq(std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(got_b[0 .. M * N * 4]))), want, dnn);
        }
        std.debug.print("  PASS MoE dec HINT{d}: GU + DN (M=4, top_k=8, odd N=67) 0-ULP!\n", .{bits});
    }
    std.debug.print("PASS [4/6] ALL MoE decode widths (HINT2/3/4/5/6/8) 0-ULP!\n", .{});
}

fn testWmmaDenseAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const widths = [_]u8{ 4, 5, 6, 8 };
    const test_ms = [_]usize{ 1, 3, 8, 9, 15, 16, 17, 33, 64, 65, 127, 128, 129, 512, 513 };
    const N: usize = 137; // two tiles of 128 or three of 64, the last one partial
    const K: usize = 1024;
    const n_blk = K / 256;
    const nan_row: usize = 14;
    const zero_row: usize = 2;

    for (widths) |bits| {
        const pw = try buildRandomPackedWeight(alloc, bits, N, K, 0x5500 + @as(u64, bits));
        defer pw.deinit(alloc);
        var prng = std.Random.DefaultPrng.init(0x6600 + @as(u64, bits));
        const ws = try alloc.alloc(f32, n_blk * N);
        defer alloc.free(ws);
        for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

        const max_m: usize = 513;
        const xq = try alloc.alloc(i8, max_m * K);
        defer alloc.free(xq);
        const xs = try alloc.alloc(f32, max_m * n_blk);
        defer alloc.free(xs);
        // Asymmetric negative values on BOTH A and B (Condition 10!)
        for (0..max_m) |m| {
            for (0..K) |k| {
                const raw = prng.random().intRangeAtMost(i32, -127, 127);
                xq[m * K + k] = @intCast(raw);
            }
            // Blocks of very different size: the sum changes when the blocks are added in another order.
            for (0..n_blk) |g| {
                const size: f32 = if (g % 2 == 1) 4096.0 else 1.0;
                xs[m * n_blk + g] = (prng.random().float(f32) - 0.5) * 0.04 * size;
            }
        }
        xs[nan_row * n_blk + 1] = std.math.nan(f32);
        // Every block sum of this row is 0. The scale products have both signs, and where all are negative
        // every product is -0: the result is +0 only when the sum starts from +0.
        @memset(xq[zero_row * K ..][0..K], 0);

        const ws_row_tmp = try alloc.alloc(f32, n_blk);
        defer alloc.free(ws_row_tmp);
        const want = try alloc.alloc(f32, max_m * N);
        defer alloc.free(want);
        for (0..N) |n| {
            for (0..n_blk) |g| ws_row_tmp[g] = ws[g * N + n];
            for (0..max_m) |m| {
                want[m * N + n] = wmmaI8RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[n * K ..][0..K], ws_row_tmp, K);
            }
        }

        for (DENSE_TILES) |tile| {
            if (!tile.has(bits)) continue;
            var name_buf: [64]u8 = undefined;
            const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_gemm_wmma_b{d}_i8{s}", .{ bits, tile.suffix }, 0);
            var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
            defer pso.deinit();

            for (test_ms) |M| {
                bump.reset();
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * K]));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M * n_blk]));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_y = try bump.allocGuarded(ctx.queue, alloc, M * N * 4);

                const params: QsRdnaHintWmmaParams = .{
                    .M = @intCast(M),
                    .N = @intCast(N),
                    .K = @intCast(K),
                    .y_stride = @intCast(N),
                    .y_col_off = 0,
                };
                const ticket = try validateHintTicket(bump.cap);
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_y, 5);
                try enc.setBytes(@ptrCast(&params), @sizeOf(QsRdnaHintWmmaParams), 6);
                try enc.launchThreadgroups(ticket, .{ tile.groups(M, N), 1, 1 }, .{ tile.threads(), 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();

                const got_b = try alloc.alignedAlloc(u8, .of(f32), M * N * 4 + GUARD_BYTES);
                defer alloc.free(got_b);
                try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                try checkGuard(got_b, M * N * 4, kname);
                try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. M * N * 4]), want[0 .. M * N], kname);
            }
            std.debug.print("  PASS {s}: M in {any}, N={d}, K={d}, signed negative A&B, NaN row 0-ULP!\n", .{ kname, test_ms, N, K });
        }
    }
    std.debug.print("PASS [5/6] Universal INT8 WMMA dense GEMM (HINT4/5/6/8) 0-ULP!\n", .{});
}

fn testWmmaMoeAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const widths = [_]u8{ 2, 3, 4, 5, 6, 8 };
    const E: usize = 8;
    const N: usize = 137; // two tiles of 128 or three of 64, the last one partial
    const K: usize = 1024;
    const n_blk = K / 256;

    // Rows per expert: an unused expert, and tiles that are full, partial and split (including >64 for BM=64).
    const cnts = [E]u32{ 1, 0, 3, 33, 7, 15, 16, 80 };
    const n_slots: usize = 1 + 3 + 33 + 7 + 15 + 16 + 80;
    // Like `pf_moe_group`, only `{ off, cnt }` is written; a kernel that reads more gets garbage.
    const einfo = try alloc.alloc(u32, 0x10000 / 4);
    defer alloc.free(einfo);
    @memset(einfo, 0xFFFF_FFFF);
    @memset(einfo[0..512], 0);
    var slot_exp: [n_slots]usize = undefined;
    var row_cur: u32 = 0;
    for (cnts, 0..) |cnt, e| {
        einfo[e * 2 + 0] = row_cur;
        einfo[e * 2 + 1] = cnt;
        @memset(slot_exp[row_cur..][0..cnt], e);
        row_cur += cnt;
    }

    const n_toks: usize = 33;
    const slot_tok = try alloc.alloc(u32, n_slots);
    defer alloc.free(slot_tok);
    const slot_w = try alloc.alloc(f32, n_slots);
    defer alloc.free(slot_w);
    for (0..n_slots) |s| {
        slot_tok[s] = @intCast((s * 7 + 2) % n_toks);
        slot_w[s] = 0.08 + 0.01 * @as(f32, @floatFromInt(s % 11));
    }

    var p_tiles = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_tiles", .fast);
    defer p_tiles.deinit();

    for (widths) |bits| {
        const pw = try buildRandomPackedWeight(alloc, bits, E * N, K, 0x8800 + @as(u64, bits));
        defer pw.deinit(alloc);
        var prng = std.Random.DefaultPrng.init(0x9900 + @as(u64, bits));
        const ws = try alloc.alloc(f32, E * N * n_blk);
        defer alloc.free(ws);
        for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

        const xq = try alloc.alloc(i8, n_slots * K);
        defer alloc.free(xq);
        const xs = try alloc.alloc(f32, n_slots * n_blk);
        defer alloc.free(xs);
        for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        // Blocks of very different size: the sum changes when the blocks are added in another order.
        for (xs, 0..) |*v, i| {
            const size: f32 = if (i % 2 == 1) 4096.0 else 1.0;
            v.* = (prng.random().float(f32) - 0.5) * 0.04 * size;
        }
        xs[2 * n_blk + 1] = std.math.nan(f32);
        @memset(xq[4 * K ..][0..K], 0); // must give +0, as in the dense test

        // GU gathers its rows with `slot_tok`; DN reads them in slot order and applies `slot_w`.
        for ([_]bool{ true, false }) |is_gu| {
            const want = try alloc.alloc(f32, n_slots * N);
            defer alloc.free(want);
            for (slot_exp, 0..) |e, slot| {
                const row = if (is_gu) slot_tok[slot] else slot;
                for (0..N) |n| {
                    const r_idx = e * N + n;
                    const y = wmmaI8RowCpuRef(xq[row * K ..][0..K], xs[row * n_blk ..][0..n_blk], pw.decoded_i8[r_idx * K ..][0..K], ws[r_idx * n_blk ..][0..n_blk], K);
                    want[slot * N + n] = if (is_gu) y else y * slot_w[slot];
                }
            }

            for (MOE_TILES) |tile| {
                var name_buf: [64]u8 = undefined;
                const part = if (is_gu) "gu" else "dn";
                const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_moe_{s}_wmma_b{d}_i8{s}", .{ part, bits, tile.suffix }, 0);
                var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
                defer pso.deinit();

                bump.reset();
                const max_tiles = tile.maxTiles(E, n_slots);
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_ei = try bump.upload(ctx.queue, std.mem.sliceAsBytes(einfo));
                const d_slot = try bump.upload(ctx.queue, if (is_gu) std.mem.sliceAsBytes(slot_tok) else std.mem.sliceAsBytes(slot_w));
                const d_count = try bump.allocGuarded(ctx.queue, alloc, 4);
                const d_tiles = try bump.allocGuarded(ctx.queue, alloc, max_tiles * 16);
                const d_y = try bump.allocGuarded(ctx.queue, alloc, n_slots * N * 4);
                const ticket = try validateHintTicket(bump.cap);

                {
                    const tp: QsRdnaHintMoeTilesParams = .{ .n_experts = E, .bm = @intCast(tile.bm), .max_tiles = @intCast(max_tiles) };
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_tiles);
                    try enc.setBuffer(bump.arena.buf.raw, d_ei, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_count, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_tiles, 2);
                    try enc.setBytes(@ptrCast(&tp), @sizeOf(QsRdnaHintMoeTilesParams), 3);
                    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                try expectMoeTiles(alloc, ctx, bump, &cnts, tile.bm, d_count, d_tiles, max_tiles);

                const params: QsRdnaHintMoeWmmaParams = .{ .N = N, .K = K, .max_tiles = @intCast(max_tiles) };
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso);
                try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_count, 5);
                try enc.setBuffer(bump.arena.buf.raw, d_tiles, 6);
                try enc.setBuffer(bump.arena.buf.raw, d_slot, 7);
                try enc.setBuffer(bump.arena.buf.raw, d_y, 8);
                try enc.setBytes(@ptrCast(&params), @sizeOf(QsRdnaHintMoeWmmaParams), 9);
                try enc.launchThreadgroups(ticket, .{ tile.groups(max_tiles, N), 1, 1 }, .{ tile.threads, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();

                const got_b = try alloc.alignedAlloc(u8, .of(f32), n_slots * N * 4 + GUARD_BYTES);
                defer alloc.free(got_b);
                try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                try checkGuard(got_b, n_slots * N * 4, kname);
                try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. n_slots * N * 4]), want, kname);
            }
        }
        std.debug.print("  PASS MoE WMMA HINT{d}: worklist, GU + DN, all tile shapes (rows per expert {any}, N={d}, K={d}, NaN row) 0-ULP!\n", .{ bits, cnts, N, K });
    }
    std.debug.print("PASS [6/6] Universal INT8 WMMA grouped MoE (HINT2/3/4/5/6/8) 0-ULP!\n", .{});
}

/// Checks the output of `qs_rdna_hint_moe_tiles`: experts and rows ascending, no write past the room given.
fn expectMoeTiles(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    bump: *ArenaBump,
    cnts: []const u32,
    bm: usize,
    d_count: usize,
    d_tiles: usize,
    max_tiles: usize,
) !void {
    const count_b = try alloc.alignedAlloc(u8, .of(u32), 4 + GUARD_BYTES);
    defer alloc.free(count_b);
    try bump.arena.buf.copyToHost(ctx.queue, count_b, d_count);
    try checkGuard(count_b, 4, "qs_rdna_hint_moe_tiles count");
    const tiles_b = try alloc.alignedAlloc(u8, .of(u32), max_tiles * 16 + GUARD_BYTES);
    defer alloc.free(tiles_b);
    try bump.arena.buf.copyToHost(ctx.queue, tiles_b, d_tiles);
    try checkGuard(tiles_b, max_tiles * 16, "qs_rdna_hint_moe_tiles list");
    const got = std.mem.bytesAsSlice(u32, tiles_b[0 .. max_tiles * 16]);

    var t: usize = 0;
    var row: usize = 0;
    for (cnts, 0..) |cnt, e| {
        var done: usize = 0;
        while (done < cnt) : (done += bm) {
            const want = [4]u32{ @intCast(e), @intCast(row + done), @intCast(@min(bm, cnt - done)), 0 };
            if (t >= max_tiles or !std.mem.eql(u32, got[t * 4 ..][0..4], &want)) {
                std.debug.print("FAIL qs_rdna_hint_moe_tiles bm={d} tile {d}: want {any}\n", .{ bm, t, want });
                return error.ParityMismatch;
            }
            t += 1;
        }
        row += cnt;
    }
    if (std.mem.bytesAsSlice(u32, count_b[0..4])[0] != t) return error.ParityMismatch;
}

fn nowNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1_000_000_000 + @as(i64, ts.nsec);
}

fn runSpeedGate(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump, max_m: usize) !void {
    std.debug.print("\n=== SPEED GATE: Dense [12288, 2048] (GDN QKVZ) GEMV vs Inline-WMMA vs Unpack+I8-WMMA ===\n", .{});
    const N: usize = 12288;
    const K: usize = 2048;
    const n_blk = K / 256;
    const ms_all = [_]usize{ 1, 2, 4, 8, 9, 12, 16, 17, 64, 128, 256, 512, 2048 };
    const widths = [_]u8{ 4, 5, 6, 8 };
    const gemv_names = [_][:0]const u8{
        "qs_rdna_hint_gemv_b4_f32",
        "qs_rdna_hint_gemv_b5_f32",
        "qs_rdna_hint_gemv_b6_f32",
        "qs_rdna_hint_gemv_b8_f32",
    };
    const wmma_names = [_][:0]const u8{
        "qs_rdna_hint_gemm_wmma_b4_i8",
        "qs_rdna_hint_gemm_wmma_b5_i8",
        "qs_rdna_hint_gemm_wmma_b6_i8",
        "qs_rdna_hint_gemm_wmma_b8_i8",
    };
    const unp_names = [_][:0]const u8{
        "qs_fmt_hint_v2_unpack_b4_i8",
        "qs_fmt_hint_v2_unpack_b5_i8",
        "qs_fmt_hint_v2_unpack_b6_i8",
        "",
    };

    var p_i8_wmma = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_gemm_wmma_b8_i8", .fast);
    defer p_i8_wmma.deinit();

    for (widths, gemv_names, wmma_names, unp_names) |bits, gemv_name, wmma_name, unp_name| {
        var p_gemv = try ctx.dev.compileKernel(.hsaco, hsaco, gemv_name, .fast);
        defer p_gemv.deinit();
        var p_wmma = try ctx.dev.compileKernel(.hsaco, hsaco, wmma_name, .fast);
        defer p_wmma.deinit();
        var p_unp: ?qs.Pipeline = if (bits < 8) try ctx.dev.compileKernel(.hsaco, hsaco, unp_name, .fast) else null;
        defer if (p_unp) |*p| p.deinit();

        bump.reset();
        const c_bytes: usize = N * n_blk * (if (bits == 8) @as(usize, 256) else @as(usize, bits) * 32);
        const m_bytes: usize = if (bits == 8) 64 else N * n_blk * (if (bits == 2) @as(usize, 20) else 16);
        const d_x_f32 = try bump.alloc(max_m * K * 4);
        const d_x_q = try bump.alloc(max_m * K);
        const d_x_s = try bump.alloc(max_m * n_blk * 4);
        const d_wq = try bump.alloc(c_bytes);
        const d_wm = try bump.alloc(m_bytes);
        const d_ws = try bump.alloc(n_blk * N * 4);
        const d_unp = try bump.alloc(N * K);
        const d_y = try bump.alloc(max_m * N * 4);

        const iters: usize = 20;
        const ticket = try validateHintTicket(bump.cap);
        std.debug.print("  HINT{d} [N={d}, K={d}]:\n", .{ bits, N, K });
        for (ms_all) |M| {
            if (M > max_m) continue;
            var gemv_us: f64 = -1.0;
            if (M <= 16) {
                const gp: QsRdnaHintGemvParams = .{ .M = @intCast(M), .N = N, .K = K, .x_stride = K, .y_stride = N, .y_col_off = 0 };
                // Warmup 3
                for (0..3) |_| {
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_gemv);
                    try enc.setBuffer(bump.arena.buf.raw, d_x_f32, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_y, 4);
                    try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintGemvParams), 5);
                    try enc.launchThreadgroups(ticket, .{ N / 8, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();
                }
                const t0 = nowNs();
                var cb = try ctx.beginCommandBuffer(true);
                for (0..iters) |_| {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_gemv);
                    try enc.setBuffer(bump.arena.buf.raw, d_x_f32, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_y, 4);
                    try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintGemvParams), 5);
                    try enc.launchThreadgroups(ticket, .{ N / 8, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                }
                _ = try cb.commitAndWait();
                const dt = @as(f64, @floatFromInt(nowNs() - t0)) / 1000.0;
                gemv_us = dt / @as(f64, @floatFromInt(iters));
            }

            // Inline-LDS WMMA
            const wp: QsRdnaHintWmmaParams = .{ .M = @intCast(M), .N = N, .K = K, .y_stride = N, .y_col_off = 0 };
            const gx: u32 = @intCast(((N + 63) / 64) * ((M + 63) / 64));
            for (0..3) |_| {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_wmma);
                try enc.setBuffer(bump.arena.buf.raw, d_x_q, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_x_s, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_y, 5);
                try enc.setBytes(@ptrCast(&wp), @sizeOf(QsRdnaHintWmmaParams), 6);
                try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
            }
            const t1 = nowNs();
            {
                var cb = try ctx.beginCommandBuffer(true);
                for (0..iters) |_| {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_wmma);
                    try enc.setBuffer(bump.arena.buf.raw, d_x_q, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_x_s, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_y, 5);
                    try enc.setBytes(@ptrCast(&wp), @sizeOf(QsRdnaHintWmmaParams), 6);
                    try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                }
                _ = try cb.commitAndWait();
            }
            const inline_us = (@as(f64, @floatFromInt(nowNs() - t1)) / 1000.0) / @as(f64, @floatFromInt(iters));

            var unpack_wmma_us: f64 = -1.0;
            if (p_unp) |pu| {
                const up: hint_v2.HintV2UnpackParams = .{ .num_blocks = @intCast(N * n_blk) };
                const ugeo = kg_fmt.launchGeometryHintV2Unpack(up.num_blocks);
                const t2 = nowNs();
                var cb = try ctx.beginCommandBuffer(true);
                for (0..iters) |_| {
                    var e1 = try cb.beginCompute();
                    try e1.bindPipeline(ticket, pu);
                    try e1.setBuffer(bump.arena.buf.raw, d_wq, 0);
                    try e1.setBuffer(bump.arena.buf.raw, d_wm, 1);
                    try e1.setBuffer(bump.arena.buf.raw, d_unp, 2);
                    try e1.setBytes(@ptrCast(&up), @sizeOf(@TypeOf(up)), 3);
                    try e1.launchThreadgroups(ticket, .{ ugeo.grid_x, 1, 1 }, .{ ugeo.tg_x, 1, 1 });
                    e1.end();
                    var e2 = try cb.beginCompute();
                    try e2.bindPipeline(ticket, p_i8_wmma);
                    try e2.setBuffer(bump.arena.buf.raw, d_x_q, 0);
                    try e2.setBuffer(bump.arena.buf.raw, d_x_s, 1);
                    try e2.setBuffer(bump.arena.buf.raw, d_unp, 2);
                    try e2.setBuffer(bump.arena.buf.raw, d_wm, 3);
                    try e2.setBuffer(bump.arena.buf.raw, d_ws, 4);
                    try e2.setBuffer(bump.arena.buf.raw, d_y, 5);
                    try e2.setBytes(@ptrCast(&wp), @sizeOf(QsRdnaHintWmmaParams), 6);
                    try e2.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ 128, 1, 1 });
                    e2.end();
                }
                _ = try cb.commitAndWait();
                unpack_wmma_us = (@as(f64, @floatFromInt(nowNs() - t2)) / 1000.0) / @as(f64, @floatFromInt(iters));
            }

            const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
            const best_us = if (unpack_wmma_us > 0 and unpack_wmma_us < inline_us) unpack_wmma_us else inline_us;
            const tops = (flops / (best_us * 1.0e-6)) / 1.0e12;
            std.debug.print("    M={d:4}: gemv={d:7.1}us  inline_wmma={d:7.1}us  unpack+wmma={d:7.1}us  (peak {d:.2} TOPS)\n", .{ M, gemv_us, inline_us, unpack_wmma_us, tops });

            for (DENSE_TILES) |tile| {
                if (!tile.has(bits)) continue;
                var name_buf: [64]u8 = undefined;
                const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_gemm_wmma_b{d}_i8{s}", .{ bits, tile.suffix }, 0);
                var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
                defer pso.deinit();
                const us = try timeLaunch(ctx, bump, ticket, pso, &.{ d_x_q, d_x_s, d_wq, d_wm, d_ws, d_y }, wp, tile.groups(M, N), tile.threads());
                std.debug.print("            _i8{s:<10} inline={d:7.1}us ({d:.2} TOPS)\n", .{ tile.suffix, us, flops / us / 1.0e6 });
            }
        }
    }
    try runMoeSpeedGate(alloc, ctx, hsaco, bump, max_m);
}

/// Average time in us of one launch, 20 launches in one command buffer after 3 to warm up.
/// The buffers are bound from 0 on, the params after them.
fn timeLaunch(
    ctx: *qs.Context,
    bump: *ArenaBump,
    ticket: op_contract.DispatchTicket,
    pso: qs.Pipeline,
    offsets: []const usize,
    params: anytype,
    groups: u32,
    threads: u32,
) !f64 {
    var us: f64 = 0.0;
    for ([_]usize{ 3, 20 }) |iters| {
        const t0 = nowNs();
        var cb = try ctx.beginCommandBuffer(true);
        for (0..iters) |_| {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, pso);
            for (offsets, 0..) |off, slot| try enc.setBuffer(bump.arena.buf.raw, off, @intCast(slot));
            try enc.setBytes(@ptrCast(&params), @sizeOf(@TypeOf(params)), @intCast(offsets.len));
            try enc.launchThreadgroups(ticket, .{ groups, 1, 1 }, .{ threads, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();
        us = @as(f64, @floatFromInt(nowNs() - t0)) / 1000.0 / @as(f64, @floatFromInt(iters));
    }
    return us;
}

/// Gate and up of the grouped MoE with the real shape, for every tile shape. The rows are spread
/// evenly over the experts; real routing is uneven, so the served choice needs a run with a real prompt.
fn runMoeSpeedGate(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump, max_m: usize) !void {
    const E = MOE_GATE_EXPERTS;
    const N = MOE_GATE_N;
    const K: usize = 2048;
    std.debug.print("\n=== SPEED GATE: MoE gate+up [{d}, {d}, {d}], top 8, even routing ===\n", .{ E, N, K });

    var p_tiles = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_tiles", .fast);
    defer p_tiles.deinit();
    for ([_]usize{ 4, 5 }) |bits| {
        for ([_]usize{ 64, 256, 512, 768, 1024, 2048 }) |M| {
            if (M > max_m) continue;
            const cnt = M * 8 / E;
            for (MOE_TILES) |tile| {
                const t = try timeMoeGateUp(alloc, ctx, hsaco, bump, p_tiles, tile, bits, K, M);
                const ops = 2.0 * @as(f64, @floatFromInt(M * 8 * N * K));
                std.debug.print("  HINT{d} M={d:4} ({d:3} rows per expert), {d} rows per tile, _i8{s}: {d:7.1}us ({d:.2} TOPS), worklist {d:.1}us\n", .{ bits, M, cnt, tile.bm, tile.suffix, t.gemm_us, ops / t.gemm_us / 1.0e6, t.list_us });
            }
        }
    }
}

const MOE_GATE_EXPERTS: usize = 256;
const MOE_GATE_N: usize = 1024;

/// Times the worklist kernel and one gate+up launch. `M` tokens, top 8, even routing.
fn timeMoeGateUp(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    hsaco: []const u8,
    bump: *ArenaBump,
    p_tiles: qs.Pipeline,
    tile: MoeTile,
    bits: usize,
    K: usize,
    M: usize,
) !struct { gemm_us: f64, list_us: f64 } {
    const E = MOE_GATE_EXPERTS;
    const N = MOE_GATE_N;
    const n_blk = K / 256;
    const n_slots = M * 8;
    const cnt = n_slots / E;
    var einfo: [E * 2]u32 = undefined;
    for (0..E) |e| {
        einfo[e * 2 + 0] = @intCast(e * cnt);
        einfo[e * 2 + 1] = @intCast(cnt);
    }
    const slot_tok = try alloc.alloc(u32, n_slots);
    defer alloc.free(slot_tok);
    for (slot_tok, 0..) |*t, s| t.* = @intCast(s * 7 % M);

    bump.reset();
    const max_tiles = tile.maxTiles(E, n_slots);
    const d_xq = try bump.alloc(M * K);
    const d_xs = try bump.alloc(M * n_blk * 4);
    const d_wq = try bump.alloc(E * N * n_blk * bits * 32);
    const d_wm = try bump.alloc(E * N * n_blk * 16);
    const d_ws = try bump.alloc(E * N * n_blk * 4);
    const d_count = try bump.alloc(4);
    const d_tiles = try bump.alloc(max_tiles * 16);
    const d_y = try bump.alloc(n_slots * N * 4);
    const d_ei = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&einfo));
    const d_slot = try bump.upload(ctx.queue, std.mem.sliceAsBytes(slot_tok));
    const ticket = try validateHintTicket(bump.cap);

    const tp: QsRdnaHintMoeTilesParams = .{ .n_experts = E, .bm = @intCast(tile.bm), .max_tiles = @intCast(max_tiles) };
    const list_us = try timeLaunch(ctx, bump, ticket, p_tiles, &.{ d_ei, d_count, d_tiles }, tp, 1, 256);

    var name_buf: [64]u8 = undefined;
    const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_moe_gu_wmma_b{d}_i8{s}", .{ bits, tile.suffix }, 0);
    var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
    defer pso.deinit();
    const params: QsRdnaHintMoeWmmaParams = .{ .N = N, .K = @intCast(K), .max_tiles = @intCast(max_tiles) };
    const gemm_us = try timeLaunch(ctx, bump, ticket, pso, &.{ d_xq, d_xs, d_wq, d_wm, d_ws, d_count, d_tiles, d_slot, d_y }, params, tile.groups(max_tiles, N), tile.threads);
    return .{ .gemm_us = gemm_us, .list_us = list_us };
}

/// S2: Verify EVERY `.kd` AMDGPU kernel descriptor in the loaded HSACO ELF has:
///   - `private_segment_fixed_size == 0` (zero stack spills)
///   - `float_denorm_mode_32 == 3` and `float_denorm_mode_16_64 == 3` (IEEE denorms preserved)
fn testHsacoDescriptors(hsaco: []const u8) !void {
    if (hsaco.len < 64 or !std.mem.eql(u8, hsaco[0..4], "\x7fELF") or hsaco[4] != 2 or hsaco[5] != 1) {
        return error.InvalidElf;
    }
    const e_shoff = std.mem.readInt(u64, hsaco[40..48], .little);
    const e_shentsize = std.mem.readInt(u16, hsaco[58..60], .little);
    const e_shnum = std.mem.readInt(u16, hsaco[60..62], .little);
    if (e_shoff == 0 or e_shentsize < 64 or e_shoff + @as(u64, e_shnum) * e_shentsize > hsaco.len) {
        return error.InvalidElf;
    }
    const shOff = struct {
        fn get(buf: []const u8, base: u64, ent: u16, idx: usize) []const u8 {
            const p: usize = @intCast(base + idx * ent);
            return buf[p..][0..64];
        }
    }.get;

    var checked: usize = 0;
    for (0..e_shnum) |si| {
        const sh = shOff(hsaco, e_shoff, e_shentsize, si);
        const sh_type = std.mem.readInt(u32, sh[4..8], .little);
        if (sh_type != 2 and sh_type != 11) continue; // SHT_SYMTAB or SHT_DYNSYM
        const sym_off: usize = @intCast(std.mem.readInt(u64, sh[24..32], .little));
        const sym_size: usize = @intCast(std.mem.readInt(u64, sh[32..40], .little));
        const str_idx: usize = std.mem.readInt(u32, sh[40..44], .little);
        const ent_size: usize = @intCast(std.mem.readInt(u64, sh[56..64], .little));
        if (ent_size < 24 or str_idx >= e_shnum) continue;
        const str_sh = shOff(hsaco, e_shoff, e_shentsize, str_idx);
        const str_off: usize = @intCast(std.mem.readInt(u64, str_sh[24..32], .little));
        const str_size: usize = @intCast(std.mem.readInt(u64, str_sh[32..40], .little));
        const strtab = hsaco[str_off .. str_off + str_size];

        var off: usize = 0;
        while (off + ent_size <= sym_size) : (off += ent_size) {
            const sym = hsaco[sym_off + off ..][0..24];
            const st_name = std.mem.readInt(u32, sym[0..4], .little);
            const st_shndx = std.mem.readInt(u16, sym[6..8], .little);
            const st_value = std.mem.readInt(u64, sym[8..16], .little);
            const st_size = std.mem.readInt(u64, sym[16..24], .little);
            if (st_name >= strtab.len or st_shndx == 0 or st_shndx >= e_shnum or st_size < 64) continue;
            const name = std.mem.sliceTo(strtab[st_name..], 0);
            if (!std.mem.endsWith(u8, name, ".kd")) continue;
            const sec = shOff(hsaco, e_shoff, e_shentsize, st_shndx);
            const sec_addr = std.mem.readInt(u64, sec[16..24], .little);
            const sec_off = std.mem.readInt(u64, sec[24..32], .little);
            const kd_off: usize = @intCast(sec_off + (st_value - sec_addr));
            if (kd_off + 64 > hsaco.len) return error.InvalidElf;
            const kd = hsaco[kd_off..][0..64];
            const priv_seg = std.mem.readInt(u32, kd[4..8], .little);
            const rsrc1 = std.mem.readInt(u32, kd[48..52], .little);
            const denorm_32 = (rsrc1 >> 16) & 3;
            const denorm_16_64 = (rsrc1 >> 18) & 3;
            if (priv_seg != 0) {
                std.debug.print("FAIL descriptor spill: {s} private_segment_fixed_size={d}\n", .{ name, priv_seg });
                return error.DescriptorSpill;
            }
            if (denorm_32 != 3 or denorm_16_64 != 3) {
                std.debug.print("FAIL descriptor denorm: {s} d32={d} d16={d} (want 3,3)\n", .{ name, denorm_32, denorm_16_64 });
                return error.DescriptorDenormMismatch;
            }
            checked += 1;
        }
        if (checked > 0) break;
    }
    if (checked == 0) return error.NoKernelDescriptorsFound;
    std.debug.print("PASS [0/8] HSACO descriptor gate: {d} kernels verified (private_segment=0, denorm_32=3, denorm_16_64=3)!\n", .{checked});
}

const QsRdnaHintHcUpMixParams = extern struct {
    M: u32,
    dim: u32,
};

const QsRdnaHintMoeGroupAnyParams = extern struct {
    C: u32,
    K: u32,
    E: u32,
    _pad: u32 = 0,
};

const QsHintMtpEhAddParams = extern struct {
    M: u32,
    dim: u32,
};

const QsHintEmbedIdxParams = extern struct {
    vocab_limit: u32,
    dim: u32,
};

const QsGemvBf16Params = extern struct {
    B: u32,
    M: u32,
    K: u32,
    y_stride_elems: u32,
    x_stride_elems: u32,
};

fn testWave4To6AndReviewGates(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = try validateHintTicket(bump.cap);

    // 1. W8A8 v_dot4_i32_iu8 dense GEMV (m1, f32, k64) across HINT4/5/6/8 at M=1,4,8 + cancelling + -0 + NaN!
    {
        const widths = [_]u8{ 4, 5, 6, 8 };
        const N: usize = 67;
        const K: usize = 2048;
        const n_blk = K / 256;
        for (widths) |bits| {
            const pw = try buildRandomPackedWeight(alloc, bits, N, K, 0xA100 + @as(u64, bits));
            defer pw.deinit(alloc);
            var prng = std.Random.DefaultPrng.init(0xA200 + @as(u64, bits));
            const ws = try alloc.alloc(f32, n_blk * N);
            defer alloc.free(ws);
            for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

            const max_m: usize = 8;
            const xq = try alloc.alloc(i8, max_m * K);
            defer alloc.free(xq);
            const xs = try alloc.alloc(f32, max_m * n_blk);
            defer alloc.free(xs);
            for (0..max_m) |m| {
                for (0..K) |k| xq[m * K + k] = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                for (0..n_blk) |g| xs[m * n_blk + g] = (prng.random().float(f32) - 0.5) * 0.04 * (if (g % 2 == 1) @as(f32, 4096.0) else 1.0);
            }
            @memset(xq[1 * K ..][0..K], 0); // -0/+0 row
            xs[2 * n_blk + 1] = std.math.nan(f32); // NaN row

            const ws_row = try alloc.alloc(f32, n_blk);
            defer alloc.free(ws_row);
            const want = try alloc.alloc(f32, max_m * N);
            defer alloc.free(want);
            for (0..N) |n| {
                for (0..n_blk) |g| ws_row[g] = ws[g * N + n];
                for (0..max_m) |m| want[m * N + n] = wmmaI8RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[n * K ..][0..K], ws_row, K);
            }

            const variants = [_]struct { suffix: []const u8, ms: []const usize, tg: u32, rows_per_wg: usize }{
                .{ .suffix = "_m1", .ms = &.{1}, .tg = 32, .rows_per_wg = 2 },
                .{ .suffix = "_f32", .ms = &.{ 1, 4, 8 }, .tg = 128, .rows_per_wg = 8 },
                .{ .suffix = "_k64", .ms = &.{ 1, 4, 8 }, .tg = 64, .rows_per_wg = 1 },
            };
            for (variants) |v| {
                var nb: [64]u8 = undefined;
                const kname = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_gemv_q8_b{d}{s}", .{ bits, v.suffix }, 0);
                var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
                defer pso.deinit();
                for (v.ms) |M| {
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * K]));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M * n_blk]));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y = try bump.allocGuarded(ctx.queue, alloc, M * N * 4);
                    const gp: QsRdnaHintGemvParams = .{ .M = @intCast(M), .N = N, .K = K, .x_stride = K, .y_stride = N, .y_col_off = 0 };
                    const gx: u32 = @intCast((N + v.rows_per_wg - 1) / v.rows_per_wg);
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, pso);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_y, 5);
                    try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintGemvParams), 6);
                    try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ v.tg, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();
                    const got_b = try alloc.alignedAlloc(u8, .of(f32), M * N * 4 + GUARD_BYTES);
                    defer alloc.free(got_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                    try checkGuard(got_b, M * N * 4, kname);
                    const got_f = std.mem.bytesAsSlice(f32, got_b[0 .. M * N * 4]);
                    if (std.mem.eql(u8, v.suffix, "_k64")) {
                        // k64 adds 4 K-stripes in tree order `(s0+s1)+(s2+s3)` instead of sequential ascending; check tight tol + NaN!
                        for (got_f, want[0 .. M * N], 0..) |g, w, idx| {
                            if (std.math.isNan(w)) {
                                if (!std.math.isNan(g)) return error.ParityMismatch;
                            } else {
                                const tol = @max(@as(f32, 1e-4), @abs(w) * 1e-4);
                                if (@abs(g - w) > tol) {
                                    std.debug.print("FAIL {s}[{d}]: got={d} want={d}\n", .{ kname, idx, g, w });
                                    return error.ParityMismatch;
                                }
                            }
                        }
                    } else {
                        try expectF32BitsEqOrNan(got_f, want[0 .. M * N], kname);
                    }
                }
            }
        }
        std.debug.print("  PASS W8A8 v_dot4 dense GEMV (m1/f32/k64 x HINT4/5/6/8, M=1/4/8, -0/NaN/guard)!\n", .{});
    }

    // 2. W8A8 MoE decode/verify (gu w1 + dn w1) across HINT2/3/4/5/6/8 at M=1 and M=8 with -0 & NaN (S5!)
    {
        const widths = [_]u8{ 2, 3, 4, 5, 6, 8 };
        const E: usize = 8;
        const top_k: usize = 8;
        const N: usize = 67;
        const K: usize = 512;
        const n_blk = K / 256;
        for (widths) |bits| {
            const pw = try buildRandomPackedWeight(alloc, bits, E * N, K, 0xB100 + @as(u64, bits));
            defer pw.deinit(alloc);
            var prng = std.Random.DefaultPrng.init(0xB200 + @as(u64, bits));
            const ws = try alloc.alloc(f32, E * N * n_blk);
            defer alloc.free(ws);
            for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

            for ([_]usize{ 1, 8 }) |M| {
                const xq = try alloc.alloc(i8, M * top_k * K);
                defer alloc.free(xq);
                const xs = try alloc.alloc(f32, M * top_k * n_blk);
                defer alloc.free(xs);
                for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                for (xs, 0..) |*v, idx| v.* = (prng.random().float(f32) - 0.5) * 0.04 * (if (idx % 2 == 1) @as(f32, 4096.0) else 1.0);
                if (M == 8) {
                    @memset(xq[1 * K ..][0..K], 0);
                    xs[2 * n_blk + 1] = std.math.nan(f32);
                }
                const topk_ids = try alloc.alloc(u32, M * top_k);
                defer alloc.free(topk_ids);
                const topk_w = try alloc.alloc(f32, M * top_k);
                defer alloc.free(topk_w);
                for (0..M * top_k) |i| {
                    topk_ids[i] = @intCast((i * 3 + 1) % E);
                    topk_w[i] = 0.05 + 0.02 * @as(f32, @floatFromInt(i % 8));
                }

                // GU w1
                {
                    var nb: [64]u8 = undefined;
                    const gun = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_moe_gu_q8_b{d}_w1", .{bits}, 0);
                    var p_gu = try ctx.dev.compileKernel(.hsaco, hsaco, gun, .fast);
                    defer p_gu.deinit();
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * K]));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M * n_blk]));
                    const d_ids = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_ids));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y = try bump.allocGuarded(ctx.queue, alloc, M * top_k * N * 4);
                    const p: QsRdnaHintMoeDecParams = .{ .M = @intCast(M), .N = N, .K = K, .top_k = top_k, .x_stride = K, .y_stride = N };
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_gu);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_ids, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 5);
                    try enc.setBuffer(bump.arena.buf.raw, d_y, 6);
                    try enc.setBytes(@ptrCast(&p), @sizeOf(QsRdnaHintMoeDecParams), 7);
                    try enc.launchThreadgroups(ticket, .{ @intCast(((N + 1) / 2) * M * top_k), 1, 1 }, .{ 32, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();
                    const want = try alloc.alloc(f32, M * top_k * N);
                    defer alloc.free(want);
                    for (0..M) |m| for (0..top_k) |s| {
                        const e = topk_ids[m * top_k + s];
                        for (0..N) |n| {
                            const r = @as(usize, e) * N + n;
                            want[(m * top_k + s) * N + n] = wmmaI8RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[r * K ..][0..K], ws[r * n_blk ..][0..n_blk], K);
                        }
                    };
                    const got_b = try alloc.alignedAlloc(u8, .of(f32), M * top_k * N * 4 + GUARD_BYTES);
                    defer alloc.free(got_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                    try checkGuard(got_b, M * top_k * N * 4, gun);
                    try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. M * top_k * N * 4]), want, gun);
                }

                // DN w1
                {
                    var nb: [64]u8 = undefined;
                    const dnn = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_moe_dn_q8_b{d}_w1", .{bits}, 0);
                    var p_dn = try ctx.dev.compileKernel(.hsaco, hsaco, dnn, .fast);
                    defer p_dn.deinit();
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs));
                    const d_ids = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_ids));
                    const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_w));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y = try bump.allocGuarded(ctx.queue, alloc, M * N * 4);
                    const p: QsRdnaHintMoeDecParams = .{ .M = @intCast(M), .N = N, .K = K, .top_k = top_k, .x_stride = K, .y_stride = N };
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_dn);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_ids, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_w, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 5);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 6);
                    try enc.setBuffer(bump.arena.buf.raw, d_y, 7);
                    try enc.setBytes(@ptrCast(&p), @sizeOf(QsRdnaHintMoeDecParams), 8);
                    try enc.launchThreadgroups(ticket, .{ @intCast(((N + 1) / 2) * M), 1, 1 }, .{ 32, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();
                    const want = try alloc.alloc(f32, M * N);
                    defer alloc.free(want);
                    for (0..M) |m| for (0..N) |n| {
                        var comb: f32 = 0.0;
                        for (0..top_k) |s| {
                            const slot = m * top_k + s;
                            const r = @as(usize, topk_ids[slot]) * N + n;
                            const y_e = wmmaI8RowCpuRef(xq[slot * K ..][0..K], xs[slot * n_blk ..][0..n_blk], pw.decoded_i8[r * K ..][0..K], ws[r * n_blk ..][0..n_blk], K);
                            comb = @mulAdd(f32, y_e, topk_w[slot], comb);
                        }
                        want[m * N + n] = comb;
                    };
                    const got_b = try alloc.alignedAlloc(u8, .of(f32), M * N * 4 + GUARD_BYTES);
                    defer alloc.free(got_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                    try checkGuard(got_b, M * N * 4, dnn);
                    try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. M * N * 4]), want, dnn);
                }
            }
        }
        std.debug.print("  PASS W8A8 MoE dec (HINT2..8, M=1 and M=8, cancelling/-0/NaN/guard) 0-ULP!\n", .{});
    }

    // 3. Wave 4-5 aux kernels: fwht256_quant_i8_w4, moe_group_any
    {
        var p_w4 = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_fwht256_quant_i8_w4", .fast);
        defer p_w4.deinit();
        const M: usize = 3;
        const K: usize = 1024;
        const n_blk = K / 256;
        var prng = std.Random.DefaultPrng.init(0xC100);
        const x = try alloc.alloc(f32, M * K);
        defer alloc.free(x);
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 4.0;
        x[256 + 7] = std.math.nan(f32);
        bump.reset();
        const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
        const d_q = try bump.allocGuarded(ctx.queue, alloc, M * K);
        const d_s = try bump.allocGuarded(ctx.queue, alloc, M * n_blk * 4);
        const rp: QsHintRotParams = .{ .M = M, .K = K, .x_row_stride = K, .y_row_stride = K };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_w4);
        try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_q, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_s, 2);
        try enc.setBytes(@ptrCast(&rp), @sizeOf(QsHintRotParams), 3);
        try enc.launchThreadgroups(ticket, .{ @intCast((M * n_blk + 3) / 4), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        const got_s_b = try alloc.alignedAlloc(u8, .of(f32), M * n_blk * 4 + GUARD_BYTES);
        defer alloc.free(got_s_b);
        try bump.arena.buf.copyToHost(ctx.queue, got_s_b, d_s);
        try checkGuard(got_s_b, M * n_blk * 4, "qs_fmt_hint_fwht256_quant_i8_w4 s");
        const got_s = std.mem.bytesAsSlice(f32, got_s_b[0 .. M * n_blk * 4]);
        var q_ref: [256]i8 = undefined;
        for (0..M) |m| for (0..n_blk) |g| {
            const want_s = fwht256QuantCpuRef(x[m * K + g * 256 ..][0..256], g * 256, &q_ref);
            const gs = got_s[m * n_blk + g];
            if (std.math.isNan(want_s)) {
                if (!std.math.isNan(gs)) return error.ParityMismatch;
            } else if (@abs(gs - want_s) > @max(@as(f32, 1e-6), @abs(want_s) * 1e-5)) {
                return error.ParityMismatch;
            }
        };

        var p_grp = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_group_any", .fast);
        defer p_grp.deinit();
        const C: usize = 517;
        const ids = try alloc.alloc(u32, C * 8);
        defer alloc.free(ids);
        const wts = try alloc.alloc(f32, C * 8);
        defer alloc.free(wts);
        for (0..C * 8) |i| {
            ids[i] = @intCast((i * 17 + 5) % 256);
            wts[i] = @as(f32, @floatFromInt((i % 13) + 1)) * 0.05;
        }
        bump.reset();
        const d_ids = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ids));
        const d_wts = try bump.upload(ctx.queue, std.mem.sliceAsBytes(wts));
        const d_ei = try bump.allocGuarded(ctx.queue, alloc, 256 * 8);
        const d_st = try bump.allocGuarded(ctx.queue, alloc, C * 8 * 4);
        const d_sw = try bump.allocGuarded(ctx.queue, alloc, C * 8 * 4);
        const d_ts = try bump.allocGuarded(ctx.queue, alloc, C * 8 * 4);
        const gp: QsRdnaHintMoeGroupAnyParams = .{ .C = C, .K = 8, .E = 256 };
        var cb2 = try ctx.beginCommandBuffer(true);
        var enc2 = try cb2.beginCompute();
        try enc2.bindPipeline(ticket, p_grp);
        try enc2.setBuffer(bump.arena.buf.raw, d_ids, 0);
        try enc2.setBuffer(bump.arena.buf.raw, d_wts, 1);
        try enc2.setBuffer(bump.arena.buf.raw, d_ei, 2);
        try enc2.setBuffer(bump.arena.buf.raw, d_st, 3);
        try enc2.setBuffer(bump.arena.buf.raw, d_sw, 4);
        try enc2.setBuffer(bump.arena.buf.raw, d_ts, 5);
        try enc2.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintMoeGroupAnyParams), 6);
        try enc2.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
        enc2.end();
        _ = try cb2.commitAndWait();
        const ei_b = try alloc.alignedAlloc(u8, .of(u32), 256 * 8 + GUARD_BYTES);
        defer alloc.free(ei_b);
        try bump.arena.buf.copyToHost(ctx.queue, ei_b, d_ei);
        try checkGuard(ei_b, 256 * 8, "qs_rdna_hint_moe_group_any einfo");
        const ei_u = std.mem.bytesAsSlice(u32, ei_b[0 .. 256 * 8]);
        var total_cnt: u32 = 0;
        for (0..256) |e| {
            if (ei_u[e * 2] != total_cnt) return error.ParityMismatch;
            total_cnt += ei_u[e * 2 + 1];
        }
        if (total_cnt != C * 8) return error.ParityMismatch;
        std.debug.print("  PASS aux Wave 4-6 kernels (fwht256_quant_i8_w4, moe_group_any C=517)!\n", .{});
    }

    // 4. S4 Negative & fail-closed tests: _m1 refuses M>1; moe_tiles overflow guards intact; mutant caught!
    {
        for ([_][:0]const u8{ "qs_rdna_hint_gemv_q8_b8_m1", "qs_rdna_hint_gemv_b8_m1_f32" }) |m1_name| {
            var pso = try ctx.dev.compileKernel(.hsaco, hsaco, m1_name, .fast);
            defer pso.deinit();
            bump.reset();
            const d_a = try bump.alloc(2 * 256 * 4);
            const d_b = try bump.alloc(64 * 256);
            const d_y = try bump.allocGuarded(ctx.queue, alloc, 2 * 64 * 4);
            const gp: QsRdnaHintGemvParams = .{ .M = 2, .N = 64, .K = 256, .x_stride = 256, .y_stride = 64, .y_col_off = 0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, pso);
            if (std.mem.indexOf(u8, m1_name, "_q8_") != null) {
                try enc.setBuffer(bump.arena.buf.raw, d_a, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_a, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_b, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_b, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_a, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_y, 5);
                try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintGemvParams), 6);
            } else {
                try enc.setBuffer(bump.arena.buf.raw, d_a, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_b, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_b, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_a, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_y, 4);
                try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintGemvParams), 5);
            }
            try enc.launchThreadgroups(ticket, .{ 32, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            const got_b = try alloc.alloc(u8, 2 * 64 * 4 + GUARD_BYTES);
            defer alloc.free(got_b);
            try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
            for (got_b) |b| if (b != GUARD_BYTE) return error.FailClosedViolated;
        }

        {
            var p_tiles = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_tiles", .fast);
            defer p_tiles.deinit();
            var ei: [512]u32 = @splat(0);
            for (0..10) |e| {
                ei[e * 2 + 0] = @intCast(e * 16);
                ei[e * 2 + 1] = 16;
            }
            bump.reset();
            const d_ei = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ei));
            const d_cnt = try bump.allocGuarded(ctx.queue, alloc, 4);
            const d_tiles = try bump.allocGuarded(ctx.queue, alloc, 2 * 16);
            const tp: QsRdnaHintMoeTilesParams = .{ .n_experts = 10, .bm = 16, .max_tiles = 2 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_tiles);
            try enc.setBuffer(bump.arena.buf.raw, d_ei, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_cnt, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_tiles, 2);
            try enc.setBytes(@ptrCast(&tp), @sizeOf(QsRdnaHintMoeTilesParams), 3);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            const cb_cnt = try alloc.alignedAlloc(u8, .of(u32), 4 + GUARD_BYTES);
            defer alloc.free(cb_cnt);
            try bump.arena.buf.copyToHost(ctx.queue, cb_cnt, d_cnt);
            try checkGuard(cb_cnt, 4, "moe_tiles overflow cnt");
            if (std.mem.bytesAsSlice(u32, cb_cnt[0..4])[0] != 10) return error.FailClosedViolated;
            const cb_t = try alloc.alignedAlloc(u8, .of(u32), 2 * 16 + GUARD_BYTES);
            defer alloc.free(cb_t);
            try bump.arena.buf.copyToHost(ctx.queue, cb_t, d_tiles);
            try checkGuard(cb_t, 2 * 16, "moe_tiles overflow list");
        }

        var a_mut = [_]f32{ 1.0, 2.0, -3.5, 0.0 };
        const b_ref = [_]f32{ 1.0, 2.0, -3.5, 0.0 };
        a_mut[2] = @bitCast(@as(u32, @bitCast(a_mut[2])) ^ 1);
        if (expectF32BitsEqOrNan(&a_mut, &b_ref, "mutant_check")) |_| {
            return error.MutantNotCaught;
        } else |_| {}

        std.debug.print("  PASS S4 negative & fail-closed tests (_m1 M=2 refusal, moe_tiles overflow guard, 1-ULP mutant)!\n", .{});
    }

    // 5. Wave 7-8 kernels: zero-LDS dedup MoE GU/DN k32 (0-ULP M=1==M=4), hc_up_mix_q8_m4 (0-ULP == m1),
    //    router_bf16_m4 (0-ULP B=1==B=4), and pack_lmh_s4 + lmh_draft_s4_m1 (0-ULP vs CPU ref)!
    {
        const QsHintGemmF32ParamsLoc = extern struct {
            B: u32,
            M: u32,
            K: u32,
            y_stride_elems: u32,
            x_stride_elems: u32,
        };
        const QsRdnaHintHcUpMixParamsLoc = extern struct { M: u32, dim: u32 };
        const QsRdnaHintLmhS4ParamsLoc = extern struct { N: u32, K: u32, src_n: u32, _pad: u32 = 0 };

        // 5a. Deduplicated MoE GU k32 (K=1024) + DN k32 (K=512): M=1 vs M=4 bit-exact row invariance!
        {
            const E: usize = 12;
            const top_k: usize = 8;
            const N: usize = 67;
            // Construct shared + unique experts across M=4 tokens (unique per token, shared across 2-4 tokens).
            const ids4 = [4 * 8]u32{
                0, 1, 2, 3, 4, 5, 6, 7,
                0, 1, 8, 9, 4, 5, 10, 11,
                2, 3, 8, 9, 6, 7, 10, 11,
                0, 2, 4, 6, 8, 10, 1, 11,
            };
            const buildDedup = struct {
                fn run(M: usize, ids: []const u32, uid: []u32, umask: []u32, uslots: []u32) u32 {
                    var cnt: u32 = 0;
                    for (0..E) |e| {
                        var mask: u32 = 0;
                        var snib: u32 = 0;
                        for (0..M) |m| {
                            for (0..top_k) |s| {
                                if (ids[m * top_k + s] == e) {
                                    mask |= (@as(u32, 1) << @intCast(m));
                                    snib |= (@as(u32, @intCast(s)) << @intCast(m * 4));
                                    break;
                                }
                            }
                        }
                        if (mask != 0) {
                            uid[cnt] = @intCast(e);
                            umask[cnt] = mask;
                            uslots[cnt] = snib;
                            cnt += 1;
                        }
                    }
                    return cnt;
                }
            }.run;

            for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |bits| {
                // GU dedup k32 (K=1024)
                {
                    const K: usize = 1024;
                    const n_blk = K / 256;
                    const pw = try buildRandomPackedWeight(alloc, bits, E * N, K, 0xE100 + @as(u64, bits));
                    defer pw.deinit(alloc);
                    var prng = std.Random.DefaultPrng.init(0xE200 + @as(u64, bits));
                    const ws = try alloc.alloc(f32, E * N * n_blk);
                    defer alloc.free(ws);
                    for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;
                    const xq = try alloc.alloc(i8, 4 * K);
                    defer alloc.free(xq);
                    const xs = try alloc.alloc(f32, 4 * n_blk);
                    defer alloc.free(xs);
                    for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                    for (xs) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.04;

                    var nb: [64]u8 = undefined;
                    const gun = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_moe_gu_dedup_q8_b{d}_k32", .{bits}, 0);
                    var p_gu = try ctx.dev.compileKernel(.hsaco, hsaco, gun, .fast);
                    defer p_gu.deinit();

                    // Run M=4
                    var uid4: [32]u32 = @splat(0);
                    var umask4: [32]u32 = @splat(0);
                    var uslots4: [32]u32 = @splat(0);
                    var ucnt4 = [1]u32{buildDedup(4, &ids4, &uid4, &umask4, &uslots4)};
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs));
                    const d_uid = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uid4));
                    const d_um = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&umask4));
                    const d_us = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uslots4));
                    const d_uc = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ucnt4));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y4 = try bump.allocGuarded(ctx.queue, alloc, 4 * top_k * N * 4);
                    const p4: QsRdnaHintMoeDecParams = .{ .M = 4, .N = N, .K = K, .top_k = top_k, .x_stride = K, .y_stride = N };
                    var cb4 = try ctx.beginCommandBuffer(true);
                    var enc4 = try cb4.beginCompute();
                    try enc4.bindPipeline(ticket, p_gu);
                    try enc4.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc4.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc4.setBuffer(bump.arena.buf.raw, d_uid, 2);
                    try enc4.setBuffer(bump.arena.buf.raw, d_um, 3);
                    try enc4.setBuffer(bump.arena.buf.raw, d_us, 4);
                    try enc4.setBuffer(bump.arena.buf.raw, d_uc, 5);
                    try enc4.setBuffer(bump.arena.buf.raw, d_wq, 6);
                    try enc4.setBuffer(bump.arena.buf.raw, d_wm, 7);
                    try enc4.setBuffer(bump.arena.buf.raw, d_ws, 8);
                    try enc4.setBuffer(bump.arena.buf.raw, d_y4, 9);
                    try enc4.setBytes(@ptrCast(&p4), @sizeOf(QsRdnaHintMoeDecParams), 10);
                    try enc4.launchThreadgroups(ticket, .{ 4 * top_k * N, 1, 1 }, .{ 32, 1, 1 });
                    enc4.end();
                    _ = try cb4.commitAndWait();
                    const got4_b = try alloc.alignedAlloc(u8, .of(f32), 4 * top_k * N * 4 + GUARD_BYTES);
                    defer alloc.free(got4_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got4_b, d_y4);
                    try checkGuard(got4_b, 4 * top_k * N * 4, gun);
                    const got4 = std.mem.bytesAsSlice(f32, got4_b[0 .. 4 * top_k * N * 4]);

                    // Run M=1 on token 0 and verify 0-ULP match with row 0 of M=4 + CPU even/odd ref!
                    var uid1: [32]u32 = @splat(0);
                    var umask1: [32]u32 = @splat(0);
                    var uslots1: [32]u32 = @splat(0);
                    var ucnt1 = [1]u32{buildDedup(1, ids4[0..8], &uid1, &umask1, &uslots1)};
                    bump.reset();
                    const d_xq1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0..K]));
                    const d_xs1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0..n_blk]));
                    const d_uid1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uid1));
                    const d_um1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&umask1));
                    const d_us1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uslots1));
                    const d_uc1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ucnt1));
                    const d_wq1 = try bump.upload(ctx.queue, pw.codes);
                    const d_wm1 = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y1 = try bump.allocGuarded(ctx.queue, alloc, top_k * N * 4);
                    const p1: QsRdnaHintMoeDecParams = .{ .M = 1, .N = N, .K = K, .top_k = top_k, .x_stride = K, .y_stride = N };
                    var cb1 = try ctx.beginCommandBuffer(true);
                    var enc1 = try cb1.beginCompute();
                    try enc1.bindPipeline(ticket, p_gu);
                    try enc1.setBuffer(bump.arena.buf.raw, d_xq1, 0);
                    try enc1.setBuffer(bump.arena.buf.raw, d_xs1, 1);
                    try enc1.setBuffer(bump.arena.buf.raw, d_uid1, 2);
                    try enc1.setBuffer(bump.arena.buf.raw, d_um1, 3);
                    try enc1.setBuffer(bump.arena.buf.raw, d_us1, 4);
                    try enc1.setBuffer(bump.arena.buf.raw, d_uc1, 5);
                    try enc1.setBuffer(bump.arena.buf.raw, d_wq1, 6);
                    try enc1.setBuffer(bump.arena.buf.raw, d_wm1, 7);
                    try enc1.setBuffer(bump.arena.buf.raw, d_ws1, 8);
                    try enc1.setBuffer(bump.arena.buf.raw, d_y1, 9);
                    try enc1.setBytes(@ptrCast(&p1), @sizeOf(QsRdnaHintMoeDecParams), 10);
                    try enc1.launchThreadgroups(ticket, .{ top_k * N, 1, 1 }, .{ 32, 1, 1 });
                    enc1.end();
                    _ = try cb1.commitAndWait();
                    const got1_b = try alloc.alignedAlloc(u8, .of(f32), top_k * N * 4 + GUARD_BYTES);
                    defer alloc.free(got1_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got1_b, d_y1);
                    try checkGuard(got1_b, top_k * N * 4, gun);
                    try expectF32BitsEq(std.mem.bytesAsSlice(f32, got1_b[0 .. top_k * N * 4]), got4[0 .. top_k * N], gun);
                    // Also check M=4 against CPU even+odd ref (0-ULP!)
                    for (0..4) |m| for (0..top_k) |s| {
                        const e = ids4[m * top_k + s];
                        for (0..N) |n| {
                            const r = @as(usize, e) * N + n;
                            var even_acc: f32 = 0.0;
                            var odd_acc: f32 = 0.0;
                            for (0..n_blk) |g| {
                                var dot: i32 = 0;
                                for (0..256) |kk| dot += @as(i32, xq[m * K + g * 256 + kk]) * @as(i32, pw.decoded_i8[r * K + g * 256 + kk]);
                                const pg = xs[m * n_blk + g] * ws[r * n_blk + g];
                                if ((g & 1) == 0) even_acc = @mulAdd(f32, @floatFromInt(dot), pg, even_acc) else odd_acc = @mulAdd(f32, @floatFromInt(dot), pg, odd_acc);
                            }
                            const want_v = even_acc + odd_acc;
                            if (@as(u32, @bitCast(got4[(m * top_k + s) * N + n])) != @as(u32, @bitCast(want_v))) return error.ParityMismatch;
                        }
                    };
                }

                // DN dedup k32 (K=512)
                {
                    const K: usize = 512;
                    const n_blk = 2;
                    const pw = try buildRandomPackedWeight(alloc, bits, E * N, K, 0xE300 + @as(u64, bits));
                    defer pw.deinit(alloc);
                    var prng = std.Random.DefaultPrng.init(0xE400 + @as(u64, bits));
                    const ws = try alloc.alloc(f32, E * N * n_blk);
                    defer alloc.free(ws);
                    for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;
                    const xq = try alloc.alloc(i8, 4 * top_k * K);
                    defer alloc.free(xq);
                    const xs = try alloc.alloc(f32, 4 * top_k * n_blk);
                    defer alloc.free(xs);
                    const topk_w = try alloc.alloc(f32, 4 * top_k);
                    defer alloc.free(topk_w);
                    for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                    for (xs) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.04;
                    for (topk_w, 0..) |*v, idx| v.* = 0.05 + 0.015 * @as(f32, @floatFromInt(idx % 8));

                    var nb: [64]u8 = undefined;
                    const dnn = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_moe_dn_dedup_q8_b{d}_k32", .{bits}, 0);
                    var p_dn = try ctx.dev.compileKernel(.hsaco, hsaco, dnn, .fast);
                    defer p_dn.deinit();

                    var uid4: [32]u32 = @splat(0);
                    var umask4: [32]u32 = @splat(0);
                    var uslots4: [32]u32 = @splat(0);
                    var ucnt4 = [1]u32{buildDedup(4, &ids4, &uid4, &umask4, &uslots4)};
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs));
                    const d_uid = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uid4));
                    const d_um = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&umask4));
                    const d_us = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uslots4));
                    const d_uc = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ucnt4));
                    const d_tw = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_w));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y4 = try bump.allocGuarded(ctx.queue, alloc, 4 * N * 4);
                    const p4: QsRdnaHintMoeDecParams = .{ .M = 4, .N = N, .K = K, .top_k = top_k, .x_stride = K, .y_stride = N };
                    var cb4 = try ctx.beginCommandBuffer(true);
                    var enc4 = try cb4.beginCompute();
                    try enc4.bindPipeline(ticket, p_dn);
                    try enc4.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc4.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc4.setBuffer(bump.arena.buf.raw, d_uid, 2);
                    try enc4.setBuffer(bump.arena.buf.raw, d_um, 3);
                    try enc4.setBuffer(bump.arena.buf.raw, d_us, 4);
                    try enc4.setBuffer(bump.arena.buf.raw, d_uc, 5);
                    try enc4.setBuffer(bump.arena.buf.raw, d_tw, 6);
                    try enc4.setBuffer(bump.arena.buf.raw, d_wq, 7);
                    try enc4.setBuffer(bump.arena.buf.raw, d_wm, 8);
                    try enc4.setBuffer(bump.arena.buf.raw, d_ws, 9);
                    try enc4.setBuffer(bump.arena.buf.raw, d_y4, 10);
                    try enc4.setBytes(@ptrCast(&p4), @sizeOf(QsRdnaHintMoeDecParams), 11);
                    try enc4.launchThreadgroups(ticket, .{ N, 1, 1 }, .{ 32, 1, 1 });
                    enc4.end();
                    _ = try cb4.commitAndWait();
                    const got4_b = try alloc.alignedAlloc(u8, .of(f32), 4 * N * 4 + GUARD_BYTES);
                    defer alloc.free(got4_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got4_b, d_y4);
                    try checkGuard(got4_b, 4 * N * 4, dnn);
                    const got4 = std.mem.bytesAsSlice(f32, got4_b[0 .. 4 * N * 4]);

                    // Run M=1 on token 0 -> 0-ULP match with row 0 of M=4!
                    var uid1: [32]u32 = @splat(0);
                    var umask1: [32]u32 = @splat(0);
                    var uslots1: [32]u32 = @splat(0);
                    var ucnt1 = [1]u32{buildDedup(1, ids4[0..8], &uid1, &umask1, &uslots1)};
                    bump.reset();
                    const d_xq1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. top_k * K]));
                    const d_xs1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. top_k * n_blk]));
                    const d_uid1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uid1));
                    const d_um1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&umask1));
                    const d_us1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uslots1));
                    const d_uc1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ucnt1));
                    const d_tw1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_w[0..top_k]));
                    const d_wq1 = try bump.upload(ctx.queue, pw.codes);
                    const d_wm1 = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y1 = try bump.allocGuarded(ctx.queue, alloc, N * 4);
                    const p1: QsRdnaHintMoeDecParams = .{ .M = 1, .N = N, .K = K, .top_k = top_k, .x_stride = K, .y_stride = N };
                    var cb1 = try ctx.beginCommandBuffer(true);
                    var enc1 = try cb1.beginCompute();
                    try enc1.bindPipeline(ticket, p_dn);
                    try enc1.setBuffer(bump.arena.buf.raw, d_xq1, 0);
                    try enc1.setBuffer(bump.arena.buf.raw, d_xs1, 1);
                    try enc1.setBuffer(bump.arena.buf.raw, d_uid1, 2);
                    try enc1.setBuffer(bump.arena.buf.raw, d_um1, 3);
                    try enc1.setBuffer(bump.arena.buf.raw, d_us1, 4);
                    try enc1.setBuffer(bump.arena.buf.raw, d_uc1, 5);
                    try enc1.setBuffer(bump.arena.buf.raw, d_tw1, 6);
                    try enc1.setBuffer(bump.arena.buf.raw, d_wq1, 7);
                    try enc1.setBuffer(bump.arena.buf.raw, d_wm1, 8);
                    try enc1.setBuffer(bump.arena.buf.raw, d_ws1, 9);
                    try enc1.setBuffer(bump.arena.buf.raw, d_y1, 10);
                    try enc1.setBytes(@ptrCast(&p1), @sizeOf(QsRdnaHintMoeDecParams), 11);
                    try enc1.launchThreadgroups(ticket, .{ N, 1, 1 }, .{ 32, 1, 1 });
                    enc1.end();
                    _ = try cb1.commitAndWait();
                    const got1_b = try alloc.alignedAlloc(u8, .of(f32), N * 4 + GUARD_BYTES);
                    defer alloc.free(got1_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got1_b, d_y1);
                    try checkGuard(got1_b, N * 4, dnn);
                    try expectF32BitsEq(std.mem.bytesAsSlice(f32, got1_b[0 .. N * 4]), got4[0..N], dnn);
                }
            }
        }

        // 5b. hc_up_mix_q8_m4 (0-ULP M=4 row0 == m1!)
        {
            const dim: usize = 128;
            for ([_]u8{ 4, 5, 6, 8 }) |bits| {
                const pw = try buildRandomPackedWeight(alloc, bits, 4 * dim, 256, 0xE500 + @as(u64, bits));
                defer pw.deinit(alloc);
                var prng = std.Random.DefaultPrng.init(0xE600 + @as(u64, bits));
                const ws = try alloc.alloc(f32, 4 * dim);
                defer alloc.free(ws);
                const xn = try alloc.alloc(f32, 4 * 4 * dim);
                defer alloc.free(xn);
                const xq = try alloc.alloc(i8, 4 * 256);
                defer alloc.free(xq);
                const xs = try alloc.alloc(f32, 4);
                defer alloc.free(xs);
                for (ws) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;
                for (xn) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
                for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                for (xs) |*v| v.* = 0.02 + prng.random().float(f32) * 0.03;

                var nb1: [64]u8 = undefined;
                var nb4: [64]u8 = undefined;
                const n1 = try std.fmt.bufPrintSentinel(&nb1, "qs_rdna_hint_hc_up_mix_q8_b{d}_m1", .{bits}, 0);
                const n4 = try std.fmt.bufPrintSentinel(&nb4, "qs_rdna_hint_hc_up_mix_q8_b{d}_m4", .{bits}, 0);
                var p1 = try ctx.dev.compileKernel(.hsaco, hsaco, n1, .fast);
                defer p1.deinit();
                var p4 = try ctx.dev.compileKernel(.hsaco, hsaco, n4, .fast);
                defer p4.deinit();

                bump.reset();
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_xn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xn));
                const d_y1 = try bump.allocGuarded(ctx.queue, alloc, dim * 4);
                const d_y4 = try bump.allocGuarded(ctx.queue, alloc, 4 * dim * 4);
                const hp1: QsRdnaHintHcUpMixParamsLoc = .{ .M = 1, .dim = dim };
                const hp4: QsRdnaHintHcUpMixParamsLoc = .{ .M = 4, .dim = dim };
                var cb = try ctx.beginCommandBuffer(true);
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p1);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_xn, 5);
                    try enc.setBuffer(bump.arena.buf.raw, d_y1, 6);
                    try enc.setBytes(@ptrCast(&hp1), @sizeOf(QsRdnaHintHcUpMixParamsLoc), 7);
                    try enc.launchThreadgroups(ticket, .{ dim / 2, 1, 1 }, .{ 32, 1, 1 });
                    enc.end();
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p4);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_xn, 5);
                    try enc.setBuffer(bump.arena.buf.raw, d_y4, 6);
                    try enc.setBytes(@ptrCast(&hp4), @sizeOf(QsRdnaHintHcUpMixParamsLoc), 7);
                    try enc.launchThreadgroups(ticket, .{ dim / 2, 1, 1 }, .{ 32, 1, 1 });
                    enc.end();
                }
                _ = try cb.commitAndWait();
                const g1 = try alloc.alignedAlloc(u8, .of(f32), dim * 4 + GUARD_BYTES);
                defer alloc.free(g1);
                const g4 = try alloc.alignedAlloc(u8, .of(f32), 4 * dim * 4 + GUARD_BYTES);
                defer alloc.free(g4);
                try bump.arena.buf.copyToHost(ctx.queue, g1, d_y1);
                try bump.arena.buf.copyToHost(ctx.queue, g4, d_y4);
                try checkGuard(g1, dim * 4, n1);
                try checkGuard(g4, 4 * dim * 4, n4);
                try expectF32BitsEq(std.mem.bytesAsSlice(f32, g1[0 .. dim * 4]), std.mem.bytesAsSlice(f32, g4[0 .. dim * 4]), n4);
            }
        }

        // 5c. router_bf16_m4 (0-ULP B=1 == B=4 + CPU match!)
        {
            var p_rtr = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_router_bf16_m4", .fast);
            defer p_rtr.deinit();
            const M: usize = 64;
            const K: usize = 512;
            var prng = std.Random.DefaultPrng.init(0xE700);
            const w_bf16 = try alloc.alloc(u16, M * K);
            defer alloc.free(w_bf16);
            const x = try alloc.alloc(f32, 4 * K);
            defer alloc.free(x);
            for (w_bf16) |*w| {
                const fv: f32 = (prng.random().float(f32) - 0.5) * 0.5;
                w.* = @truncate(@as(u32, @bitCast(fv)) >> 16);
            }
            for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;

            bump.reset();
            const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_bf16));
            const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
            const d_y1 = try bump.allocGuarded(ctx.queue, alloc, M * 4);
            const d_y4 = try bump.allocGuarded(ctx.queue, alloc, 4 * M * 4);
            const rp1: QsHintGemmF32ParamsLoc = .{ .B = 1, .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
            const rp4: QsHintGemmF32ParamsLoc = .{ .B = 4, .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
            var cb = try ctx.beginCommandBuffer(true);
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_rtr);
                try enc.setBuffer(bump.arena.buf.raw, d_y1, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
                try enc.setBytes(@ptrCast(&rp1), @sizeOf(QsHintGemmF32ParamsLoc), 3);
                try enc.launchThreadgroups(ticket, .{ M, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
            }
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_rtr);
                try enc.setBuffer(bump.arena.buf.raw, d_y4, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
                try enc.setBytes(@ptrCast(&rp4), @sizeOf(QsHintGemmF32ParamsLoc), 3);
                try enc.launchThreadgroups(ticket, .{ M, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
            }
            _ = try cb.commitAndWait();
            const g1 = try alloc.alignedAlloc(u8, .of(f32), M * 4 + GUARD_BYTES);
            defer alloc.free(g1);
            const g4 = try alloc.alignedAlloc(u8, .of(f32), 4 * M * 4 + GUARD_BYTES);
            defer alloc.free(g4);
            try bump.arena.buf.copyToHost(ctx.queue, g1, d_y1);
            try bump.arena.buf.copyToHost(ctx.queue, g4, d_y4);
            try checkGuard(g1, M * 4, "router_bf16_m4 B=1");
            try checkGuard(g4, 4 * M * 4, "router_bf16_m4 B=4");
            const s1 = std.mem.bytesAsSlice(f32, g1[0 .. M * 4]);
            const s4 = std.mem.bytesAsSlice(f32, g4[0 .. 4 * M * 4]);
            try expectF32BitsEq(s1, s4[0..M], "router_bf16_m4 B=1==B=4");
            for (0..4) |b| for (0..M) |m| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const wf: f32 = @bitCast(@as(u32, w_bf16[m * K + k]) << 16);
                    acc += @as(f64, wf) * @as(f64, x[b * K + k]);
                }
                if (@abs(s4[b * M + m] - @as(f32, @floatCast(acc))) > 1e-4) return error.ParityMismatch;
            };
        }

        // 5d. pack_lmh_s4 + lmh_draft_s4_m1 (0-ULP vs CPU ref!)
        {
            var p_pack = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_pack_lmh_s4", .fast);
            defer p_pack.deinit();
            var p_draft = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_lmh_draft_s4_m1", .fast);
            defer p_draft.deinit();
            const N: usize = 67;
            const src_n: usize = 100;
            const K: usize = 512;
            const n_blk = K / 256;
            var prng = std.Random.DefaultPrng.init(0xE800);
            const w_q8 = try alloc.alloc(i8, src_n * K);
            defer alloc.free(w_q8);
            const w_s8 = try alloc.alloc(f32, n_blk * src_n);
            defer alloc.free(w_s8);
            const x_q = try alloc.alloc(i8, K);
            defer alloc.free(x_q);
            const x_s = try alloc.alloc(f32, n_blk);
            defer alloc.free(x_s);
            for (w_q8) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
            for (w_s8) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;
            for (x_q) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
            for (x_s) |*v| v.* = 0.02 + prng.random().float(f32) * 0.03;

            bump.reset();
            const d_wq8 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_q8));
            const d_ws8 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_s8));
            const d_wq4 = try bump.alloc(N * (K / 2));
            const d_ws4 = try bump.alloc(n_blk * N * 4);
            const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x_q));
            const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x_s));
            const d_y = try bump.allocGuarded(ctx.queue, alloc, N * 4);
            const lp: QsRdnaHintLmhS4ParamsLoc = .{ .N = N, .K = K, .src_n = src_n };
            var cb = try ctx.beginCommandBuffer(true);
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_pack);
                try enc.setBuffer(bump.arena.buf.raw, d_wq8, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_ws8, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wq4, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_ws4, 3);
                try enc.setBytes(@ptrCast(&lp), @sizeOf(QsRdnaHintLmhS4ParamsLoc), 4);
                try enc.launchThreadgroups(ticket, .{ N, 1, 1 }, .{ 128, 1, 1 });
                enc.end();
            }
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_draft);
                try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wq4, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_ws4, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_y, 4);
                try enc.setBytes(@ptrCast(&lp), @sizeOf(QsRdnaHintLmhS4ParamsLoc), 5);
                try enc.launchThreadgroups(ticket, .{ (N + 1) / 2, 1, 1 }, .{ 32, 1, 1 });
                enc.end();
            }
            _ = try cb.commitAndWait();
            const got_b = try alloc.alignedAlloc(u8, .of(f32), N * 4 + GUARD_BYTES);
            defer alloc.free(got_b);
            try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
            try checkGuard(got_b, N * 4, "lmh_draft_s4_m1");
            const got = std.mem.bytesAsSlice(f32, got_b[0 .. N * 4]);
            for (0..N) |n| {
                var acc: f32 = 0.0;
                for (0..n_blk) |g| {
                    var dot: i32 = 0;
                    for (0..256) |kk| {
                        const iv: i32 = w_q8[n * K + g * 256 + kk];
                        const q: i32 = if (iv >= 0) @divTrunc(iv * 7 + 63, 127) else -@divTrunc((-iv) * 7 + 63, 127);
                        const qc: i32 = @max(-7, @min(7, q));
                        dot += qc * @as(i32, x_q[g * 256 + kk]);
                    }
                    const s4 = w_s8[g * src_n + n] * (127.0 / 7.0);
                    acc = @mulAdd(f32, @floatFromInt(dot), x_s[g] * s4, acc);
                }
                if (@as(u32, @bitCast(got[n])) != @as(u32, @bitCast(acc))) return error.ParityMismatch;
            }
        }
        std.debug.print("  PASS Wave 7-8 kernels (moe_gu/dn_dedup_k32 HINT2..8, hc_up_mix_q8_m4, router_bf16_m4, lmh_draft_s4_m1) 0-ULP!\n", .{});
    }
    std.debug.print("PASS [7/8] Wave 4-8 W8A8/aux/dedup/negative/fail-closed gates!\n", .{});
}

/// B1: Verify HF head-order (`hk = hv >> 1`) GDN recurrence parity:
///   `pf_gdn_scan_hf(5)` == `pf_gdn_scan_hf(4) + k_delta128_cb_hf(1)` == `pf_gdn_scan_hf(1) + k_delta128_b4_fast_hf(4)`.
fn testHfGdnParity(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    var p_scan = ctx.dev.compileKernel(.hsaco, hsaco, "pf_gdn_scan_hf", .fast) catch {
        std.debug.print("SKIP [8/8] HF GDN parity (pf_gdn_scan_hf not in standalone HINT HSACO)\n", .{});
        return;
    };
    defer p_scan.deinit();
    var p_cb = try ctx.dev.compileKernel(.hsaco, hsaco, "k_delta128_cb_hf", .fast);
    defer p_cb.deinit();
    var p_b4 = try ctx.dev.compileKernel(.hsaco, hsaco, "k_delta128_b4_fast_hf", .fast);
    defer p_b4.deinit();

    const ticket = try validateHintTicket(bump.cap);
    const n_tok: u32 = 5;
    const qkv_rows: usize = 16;
    const state_elems: usize = 32 * 128 * 128;
    var prng = std.Random.DefaultPrng.init(0xD100);
    const qkv_init = try alloc.alloc(f32, qkv_rows * 8192);
    defer alloc.free(qkv_init);
    for (qkv_init) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
    const ba = try alloc.alloc(f32, n_tok * 64);
    defer alloc.free(ba);
    for (ba) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.4;
    const dt_bias = try alloc.alloc(f32, 32);
    defer alloc.free(dt_bias);
    const ssm_a = try alloc.alloc(f32, 32);
    defer alloc.free(ssm_a);
    const ssm_norm = try alloc.alloc(f32, 128);
    defer alloc.free(ssm_norm);
    for (0..32) |h| {
        dt_bias[h] = -0.2 + 0.01 * @as(f32, @floatFromInt(h));
        ssm_a[h] = -0.5 - 0.02 * @as(f32, @floatFromInt(h));
    }
    for (ssm_norm) |*v| v.* = 1.0;

    // Run A: pf_gdn_scan_hf(5)
    const st_a = try alloc.alloc(f32, state_elems);
    defer alloc.free(st_a);
    const out_a = try alloc.alloc(f32, 4096);
    defer alloc.free(out_a);
    {
        bump.reset();
        const d_q8 = try bump.alloc(64 * 1024);
        const d_qkv = try bump.upload(ctx.queue, std.mem.sliceAsBytes(qkv_init));
        const d_z = try bump.alloc(n_tok * 4096 * 4);
        const d_ba = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ba));
        const zero_st = try alloc.alloc(f32, state_elems);
        defer alloc.free(zero_st);
        @memset(zero_st, 0.0);
        const d_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(zero_st));
        const d_dt = try bump.upload(ctx.queue, std.mem.sliceAsBytes(dt_bias));
        const d_sa = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_a));
        const d_sn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_norm));
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_scan);
        try enc.setBuffer(bump.arena.buf.raw, d_q8, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_qkv, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_z, 2);
        try enc.setBuffer(bump.arena.buf.raw, d_ba, 3);
        try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
        try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
        try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
        try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
        try enc.setBytes(@ptrCast(&n_tok), 4, 8);
        try enc.launchThreadgroups(ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(st_a), d_st);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(out_a), d_qkv + (4 * 8192 + 4096) * 4);
    }

    // Run B: pf_gdn_scan_hf(4) + k_delta128_cb_hf(1)
    const st_b = try alloc.alloc(f32, state_elems);
    defer alloc.free(st_b);
    const out_b = try alloc.alloc(f32, 4096);
    defer alloc.free(out_b);
    {
        bump.reset();
        const d_q8 = try bump.alloc(64 * 1024);
        const d_qkv = try bump.upload(ctx.queue, std.mem.sliceAsBytes(qkv_init));
        const d_z = try bump.alloc(n_tok * 4096 * 4);
        const d_ba = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ba));
        const zero_st = try alloc.alloc(f32, state_elems);
        defer alloc.free(zero_st);
        @memset(zero_st, 0.0);
        const d_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(zero_st));
        const d_dt = try bump.upload(ctx.queue, std.mem.sliceAsBytes(dt_bias));
        const d_sa = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_a));
        const d_sn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_norm));
        const four: u32 = 4;
        var cb = try ctx.beginCommandBuffer(true);
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_scan);
            try enc.setBuffer(bump.arena.buf.raw, d_q8, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_qkv, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_z, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_ba, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
            try enc.setBytes(@ptrCast(&four), 4, 8);
            try enc.launchThreadgroups(ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_cb);
            try enc.setBuffer(bump.arena.buf.raw, d_q8, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_qkv + 4 * 8192 * 4, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_z + 4 * 4096 * 4, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_ba + 4 * 64 * 4, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
            for (0..4) |si| try enc.setBuffer(bump.arena.buf.raw, d_st, @intCast(8 + si));
            try enc.launchThreadgroups(ticket, .{ 256, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(st_b), d_st);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(out_b), d_qkv + (4 * 8192 + 4096) * 4);
    }

    // Run C: pf_gdn_scan_hf(1) + k_delta128_b4_fast_hf(4)
    const st_c = try alloc.alloc(f32, state_elems);
    defer alloc.free(st_c);
    const out_c = try alloc.alloc(f32, 4096);
    defer alloc.free(out_c);
    {
        bump.reset();
        const d_q8 = try bump.alloc(64 * 1024);
        const d_qkv = try bump.upload(ctx.queue, std.mem.sliceAsBytes(qkv_init));
        const d_z = try bump.alloc(n_tok * 4096 * 4);
        const d_ba = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ba));
        const zero_st = try alloc.alloc(f32, state_elems);
        defer alloc.free(zero_st);
        @memset(zero_st, 0.0);
        const d_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(zero_st));
        const d_ck0 = try bump.alloc(state_elems * 4);
        const d_ck1 = try bump.alloc(state_elems * 4);
        const d_ck2 = try bump.alloc(state_elems * 4);
        const d_ck3 = try bump.alloc(state_elems * 4);
        const d_dt = try bump.upload(ctx.queue, std.mem.sliceAsBytes(dt_bias));
        const d_sa = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_a));
        const d_sn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_norm));
        const one: u32 = 1;
        var cb = try ctx.beginCommandBuffer(true);
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_scan);
            try enc.setBuffer(bump.arena.buf.raw, d_q8, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_qkv, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_z, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_ba, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
            try enc.setBytes(@ptrCast(&one), 4, 8);
            try enc.launchThreadgroups(ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_b4);
            try enc.setBuffer(bump.arena.buf.raw, d_q8, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_qkv + 1 * 8192 * 4, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_z + 1 * 4096 * 4, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_ba + 1 * 64 * 4, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
            try enc.setBuffer(bump.arena.buf.raw, d_ck0, 8);
            try enc.setBuffer(bump.arena.buf.raw, d_ck1, 9);
            try enc.setBuffer(bump.arena.buf.raw, d_ck2, 10);
            try enc.setBuffer(bump.arena.buf.raw, d_ck3, 11);
            try enc.launchThreadgroups(ticket, .{ 256, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(st_c), d_ck3);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(out_c), d_qkv + (4 * 8192 + 4096) * 4);
    }

    var max_out_ab: f32 = 0;
    var max_st_ab: f32 = 0;
    var max_out_ac: f32 = 0;
    var max_st_ac: f32 = 0;
    for (out_a, out_b, out_c) |a, b, c| {
        max_out_ab = @max(max_out_ab, @abs(a - b));
        max_out_ac = @max(max_out_ac, @abs(a - c));
    }
    for (st_a, st_b, st_c) |a, b, c| {
        max_st_ab = @max(max_st_ab, @abs(a - b));
        max_st_ac = @max(max_st_ac, @abs(a - c));
    }
    if (max_out_ab > 1e-4 or max_st_ab > 1e-4 or max_out_ac > 1e-4 or max_st_ac > 1e-4) {
        std.debug.print("FAIL HF GDN parity: (4+1) out={e} st={e}, (1+4) out={e} st={e}\n", .{ max_out_ab, max_st_ab, max_out_ac, max_st_ac });
        return error.ParityMismatch;
    }
    std.debug.print("PASS [8/8] HF GDN head-order parity: scan(5) == scan(4)+cb(1) (out={e}, st={e}) == scan(1)+b4(4) (out={e}, st={e})!\n", .{ max_out_ab, max_st_ab, max_out_ac, max_st_ac });
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const args = try init.minimal.args.toSlice(alloc);
    defer alloc.free(args);
    if (args.len < 2) {
        std.debug.print("usage: qs-rdna-hint-verify <hsaco_path> [--bench] [--max-m N]\n", .{});
        std.process.exit(2);
    }
    const hsaco_path = args[1];
    var do_bench = false;
    var max_m: usize = 512;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--bench")) {
            do_bench = true;
        } else if (std.mem.eql(u8, args[i], "--max-m") and i + 1 < args.len) {
            i += 1;
            max_m = try std.fmt.parseInt(usize, args[i], 10);
        }
    }

    const hsaco = try std.Io.Dir.cwd().readFileAlloc(init.io, hsaco_path, alloc, .limited(64 * 1024 * 1024));
    defer alloc.free(hsaco);

    var ctx = try qs.Context.initBackend(alloc, .rdna4_hsa);
    defer ctx.deinit();

    const arena_bytes: usize = 512 * 1024 * 1024;
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();
    var bump: ArenaBump = .{ .arena = &arena, .cap = arena_bytes };

    try testHsacoDescriptors(hsaco);
    try testUnpackAll30848(alloc, &ctx, hsaco, &bump);
    try testRotAndQuant(alloc, &ctx, hsaco, &bump);
    try testGemvAll(alloc, &ctx, hsaco, &bump);
    try testMoeDecAll(alloc, &ctx, hsaco, &bump);
    try testWmmaDenseAll(alloc, &ctx, hsaco, &bump);
    try testWmmaMoeAll(alloc, &ctx, hsaco, &bump);
    try testWave4To6AndReviewGates(alloc, &ctx, hsaco, &bump);
    try testHfGdnParity(alloc, &ctx, hsaco, &bump);
    if (do_bench) {
        try runSpeedGate(alloc, &ctx, hsaco, &bump, max_m);
    }
    std.debug.print("\nALL RDNA HINT2-8 HARDWARE GATES PASSED!\n", .{});
}
