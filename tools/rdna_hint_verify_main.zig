// SPDX-License-Identifier: Apache-2.0
//! Live Direct-ROCr HSA Hardware Parity & Speed Gate for AMD RDNA HINT2–8 Kernels
//! (`gfx1151` Strix Halo & `gfx1201` R9700).
//!
//! Zero `libamdhip64`, zero runtime JIT. Allocates real device VRAM via `qs.Context` (`.rdna4_hsa`)
//! so both parity and bandwidth/TFLOPs speed gates run on real local GDDR6 (R9700) / unified DRAM (Halo).
//! Every launched HINT2-8 kernel (all 121 kernels across unpack, rotation/aux, W8A8 dense GEMV,
//! dense WMMA, HC up-mix, MoE decode/dedup, MoE WMMA, S4 draft LM-head, and HF GDN) is GPU value-tested
//! with guard bytes, edge values, and GPU-level mutant checks.

const std = @import("std");
const qs = @import("quicksilver");
const kg_fmt = @import("quickgroup_formats");
const kg_rec = @import("quickgroup_rdna_recurrent");
const hint_v2 = kg_fmt.hint_v2;
const op_contract = qs.op_contract;

const HintRoute = enum(u8) { rdna4 };
const HintVerifyArg = enum { out };
const HINT_ALL_KERNELS = [_][:0]const u8{
    // Unpack (5)
    "qs_fmt_hint_v2_unpack_b2_i8",             "qs_fmt_hint_v2_unpack_b3_i8",             "qs_fmt_hint_v2_unpack_b4_i8",
    "qs_fmt_hint_v2_unpack_b5_i8",             "qs_fmt_hint_v2_unpack_b6_i8",
    // Rotation & aux (12)
    "qs_fmt_hint_fwht256_quant_i8_w4",         "qs_fmt_hint_swiglu_fwht256_quant_i8_w4",  "qs_fmt_hint_scale_silu_fwht256_quant_i8",
    "qs_fmt_hint_gdn_norm_gate_fwht256_q8",    "qs_fmt_hint_hc_comb_norm_f32",            "qs_fmt_hint_hc_comb_norm_fwht256_q8",
    "qs_fmt_hint_inject_f32",                  "qs_fmt_hint_gemm_f32_f32",                "qs_fmt_hint_gemm_f32_tall",
    "qs_fmt_hint_router_bf16_m4",              "qs_fmt_hint_mtp_eh_add_f32",              "qs_fmt_hint_embed_bf16_idx_f32",
    // Dense W8A8 GEMV + HC up-mix + S4 draft LM-head (26)
    "qs_rdna_hint_gemv_q8_b4_m1",              "qs_rdna_hint_gemv_q8_b5_m1",              "qs_rdna_hint_gemv_q8_b6_m1",
    "qs_rdna_hint_gemv_q8_b8_m1",              "qs_rdna_hint_gemv_q8_b4_f32",             "qs_rdna_hint_gemv_q8_b5_f32",
    "qs_rdna_hint_gemv_q8_b6_f32",             "qs_rdna_hint_gemv_q8_b8_f32",             "qs_rdna_hint_gemv_q8_b4_k64",
    "qs_rdna_hint_gemv_q8_b5_k64",             "qs_rdna_hint_gemv_q8_b6_k64",             "qs_rdna_hint_gemv_q8_b8_k64",
    "qs_rdna_hint_hc_up_mix_q8_b4_m1",         "qs_rdna_hint_hc_up_mix_q8_b5_m1",         "qs_rdna_hint_hc_up_mix_q8_b6_m1",
    "qs_rdna_hint_hc_up_mix_q8_b8_m1",         "qs_rdna_hint_hc_up_mix_q8_b4_m4",         "qs_rdna_hint_hc_up_mix_q8_b5_m4",
    "qs_rdna_hint_hc_up_mix_q8_b6_m4",         "qs_rdna_hint_hc_up_mix_q8_b8_m4",         "qs_rdna_hint_hc_up_mix_q8_b4_f32",
    "qs_rdna_hint_hc_up_mix_q8_b5_f32",        "qs_rdna_hint_hc_up_mix_q8_b6_f32",        "qs_rdna_hint_hc_up_mix_q8_b8_f32",
    "qs_rdna_hint_pack_lmh_s4",                "qs_rdna_hint_lmh_draft_s4_m1",
    // Dense WMMA + HC up-mix WMMA (13)
    "qs_rdna_hint_gemm_wmma_b4_i8",            "qs_rdna_hint_gemm_wmma_b5_i8",            "qs_rdna_hint_gemm_wmma_b6_i8",
    "qs_rdna_hint_gemm_wmma_b8_i8",            "qs_rdna_hint_gemm_wmma_b4_i8_t128",       "qs_rdna_hint_gemm_wmma_b5_i8_t128",
    "qs_rdna_hint_gemm_wmma_b6_i8_t128",       "qs_rdna_hint_gemm_wmma_b8_i8_t128",       "qs_rdna_hint_gemm_wmma_b4_i8_m128_k256",
    "qs_rdna_hint_hc_up_mix_b4_i8",            "qs_rdna_hint_hc_up_mix_b5_i8",            "qs_rdna_hint_hc_up_mix_b6_i8",
    "qs_rdna_hint_hc_up_mix_b8_i8",
    // MoE decode W8A8 (24)
    "qs_rdna_hint_moe_gu_q8_b2_k64",           "qs_rdna_hint_moe_gu_q8_b3_k64",           "qs_rdna_hint_moe_gu_q8_b4_k64",
    "qs_rdna_hint_moe_gu_q8_b5_k64",           "qs_rdna_hint_moe_gu_q8_b6_k64",           "qs_rdna_hint_moe_gu_q8_b8_k64",
    "qs_rdna_hint_moe_dn_q8_b2_w1",            "qs_rdna_hint_moe_dn_q8_b3_w1",            "qs_rdna_hint_moe_dn_q8_b4_w1",
    "qs_rdna_hint_moe_dn_q8_b5_w1",            "qs_rdna_hint_moe_dn_q8_b6_w1",            "qs_rdna_hint_moe_dn_q8_b8_w1",
    "qs_rdna_hint_moe_gu_dedup_q8_b2_k32",     "qs_rdna_hint_moe_gu_dedup_q8_b3_k32",     "qs_rdna_hint_moe_gu_dedup_q8_b4_k32",
    "qs_rdna_hint_moe_gu_dedup_q8_b5_k32",     "qs_rdna_hint_moe_gu_dedup_q8_b6_k32",     "qs_rdna_hint_moe_gu_dedup_q8_b8_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b2_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b3_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b4_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b5_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b6_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b8_k32",
    // MoE WMMA + group/tiles (38)
    "qs_rdna_hint_moe_tiles",                  "qs_rdna_hint_moe_group_any",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b3_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b4_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b6_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b8_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b3_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b4_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b5_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b6_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b8_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_t32_k256", "qs_rdna_hint_moe_gu_wmma_b3_i8_t32_k256", "qs_rdna_hint_moe_gu_wmma_b4_i8_t32_k256",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_t32_k256", "qs_rdna_hint_moe_gu_wmma_b6_i8_t32_k256", "qs_rdna_hint_moe_gu_wmma_b8_i8_t32_k256",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_t32_k256", "qs_rdna_hint_moe_dn_wmma_b3_i8_t32_k256", "qs_rdna_hint_moe_dn_wmma_b4_i8_t32_k256",
    "qs_rdna_hint_moe_dn_wmma_b5_i8_t32_k256", "qs_rdna_hint_moe_dn_wmma_b6_i8_t32_k256", "qs_rdna_hint_moe_dn_wmma_b8_i8_t32_k256",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_t64_n128_k128", "qs_rdna_hint_moe_gu_wmma_b3_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_t64_n128_k128", "qs_rdna_hint_moe_gu_wmma_b5_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b6_i8_t64_n128_k128", "qs_rdna_hint_moe_gu_wmma_b8_i8_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b3_i8_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b4_i8_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b5_i8_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b6_i8_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b8_i8_t64_n128_k128",
    // HF GDN (3)
    "pf_gdn_scan_hf",                          "k_delta128_cb_hf",                        "k_delta128_b4_fast_hf",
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

const QsHintGdnNormGateParams = extern struct {
    B: u32,
    v_heads: u32,
    out_row_stride_elems: u32,
    out_offset_elems: u32,
    z_row_stride_elems: u32,
    dst_row_stride_elems: u32,
    eps: f32,
    _pad: u32 = 0,
};

const QsHintHcCombNormParams = extern struct {
    B: u32,
    dim: u32,
    inject_stride_elems: u32,
    shexp_gate_stride_elems: u32,
    has_shexp: u32,
    write_norm: u32,
    eps: f32,
    _pad: u32 = 0,
};

const QsHintGemmF32Params = extern struct {
    B: u32,
    M: u32,
    K: u32,
    y_stride_elems: u32,
    x_stride_elems: u32,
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

const QsRdnaHintGemvParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    x_stride: u32,
    y_stride: u32,
    y_col_off: u32,
};

const QsRdnaHintHcUpMixParams = extern struct {
    M: u32,
    dim: u32,
};

const QsRdnaHintLmhS4Params = extern struct {
    N: u32,
    K: u32,
    src_n: u32,
    _pad: u32 = 0,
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

const QsRdnaHintMoeGroupAnyParams = extern struct {
    C: u32,
    K: u32,
    E: u32,
    _pad: u32 = 0,
};

/// Output tile of a dense WMMA kernel: `bm` rows by `bn` columns.
const DenseTile = struct {
    suffix: []const u8,
    bm: usize,
    bn: usize,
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
    .{ .suffix = "_t64_n128_k128", .bm = 64, .bn = 128, .threads = 256 },
};

fn splitmix64Sign(k: u64) f32 {
    var z = k +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

fn rintRneF32(x: f32) f32 {
    const r = @round(x);
    if (@abs(x - r) == 0.5) {
        const ri: i32 = @intFromFloat(r);
        if ((ri & 1) != 0) return if (r > 0.0) r - 1.0 else r + 1.0;
    }
    return r;
}

fn sigmoidCpuF32(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    if (x >= 0.0) return @floatCast(1.0 / (1.0 + @exp(-@as(f64, x))));
    const e = @exp(@as(f64, x));
    return @floatCast(e / (1.0 + e));
}

fn siluCpuF32(x: f32) f32 {
    return x * sigmoidCpuF32(x);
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

/// Exact CPU reference for 4-stripe tree reduction (`gemv_q8_b*_k64`, `moe_gu_q8_b*_k64`).
fn k64RowCpuRef(x_q: []const i8, x_s: []const f32, w_i8: []const i8, w_s: []const f32, K: usize) f32 {
    const n_blk = K / 256;
    var part = [4]f32{ 0.0, 0.0, 0.0, 0.0 };
    for (0..n_blk) |g| {
        var cg: i32 = 0;
        const base = g * 256;
        for (0..256) |k| cg += @as(i32, x_q[base + k]) * @as(i32, w_i8[base + k]);
        part[g & 3] = @mulAdd(f32, @as(f32, @floatFromInt(cg)), x_s[g] * w_s[g], part[g & 3]);
    }
    return (part[0] + part[1]) + (part[2] + part[3]);
}

/// Exact CPU reference for HC up-mix (`K = 256`, `N_total = 4 * dim`).
fn hcUpMixCpuRef(x_q_row: []const i8, x_s_val: f32, w_i8_all: []const i8, w_s_all: []const f32, xn_row: []const f32, dim: usize, n: usize) f32 {
    var mix: f32 = 0.0;
    for (0..4) |c| {
        const gn = c * dim + n;
        var dot: i32 = 0;
        for (0..256) |k| dot += @as(i32, x_q_row[k]) * @as(i32, w_i8_all[gn * 256 + k]);
        const gate: f32 = @as(f32, @floatFromInt(dot)) * (x_s_val * w_s_all[gn]);
        mix = @mulAdd(f32, xn_row[gn], sigmoidCpuF32(gate), mix);
    }
    return mix * 0.25;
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

fn expectF32CloseOrNan(got: []const f32, want: []const f32, abs_tol: f32, rel_tol: f32, label: []const u8) !void {
    if (got.len != want.len) return error.LengthMismatch;
    var bad: usize = 0;
    for (got, want, 0..) |g, w, i| {
        if (std.math.isNan(w)) {
            if (!std.math.isNan(g)) {
                if (bad < 5) std.debug.print("FAIL {s}[{d}]: got={d} want=NaN\n", .{ label, i, g });
                bad += 1;
            }
        } else {
            const tol = @max(abs_tol, @abs(w) * rel_tol);
            if (!std.math.isFinite(g) or @abs(g - w) > tol) {
                if (bad < 5) std.debug.print("FAIL {s}[{d}]: got={d} want={d} diff={e} tol={e}\n", .{ label, i, g, w, @abs(g - w), tol });
                bad += 1;
            }
        }
    }
    if (bad > 0) return error.ParityMismatch;
}

/// Compare quantized `i8` codes & `f32` scales when an upstream transcendental (`exp2`) may differ by ~1 ULP.
fn expectQuantClose(got_q: []const i8, got_s: []const f32, want_q: []const i8, want_s: []const f32, label: []const u8) !void {
    try expectF32CloseOrNan(got_s, want_s, 1e-6, 1e-5, label);
    const n_blk = want_s.len;
    for (0..n_blk) |b| {
        if (std.math.isNan(want_s[b])) continue;
        var off1: usize = 0;
        for (0..256) |k| {
            const g = got_q[b * 256 + k];
            const w = want_q[b * 256 + k];
            const d: i32 = @as(i32, g) - @as(i32, w);
            if (d < -1 or d > 1) {
                std.debug.print("FAIL {s} blk={d}[{d}]: got_q={d} want_q={d}\n", .{ label, b, k, g, w });
                return error.ParityMismatch;
            }
            if (d != 0) off1 += 1;
        }
        if (off1 > 8) {
            std.debug.print("FAIL {s} blk={d}: {d} +/-1 code diffs\n", .{ label, b, off1 });
            return error.ParityMismatch;
        }
    }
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

/// [0/8] Verify EVERY `.kd` AMDGPU kernel descriptor in the loaded HSACO ELF has:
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
        if (sh_type != 2 and sh_type != 11) continue;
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

/// [1/8] Unpack all 30,848 HINT2-6 pairs bit-exact + SHA-256 against `formula_lut.py`.
fn testUnpackAll30848(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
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
    std.debug.print("PASS [1/8] ALL 30,848 HINT2-6 v2 pairs bit-exact on GPU!\n", .{});
}

/// [2/8] ALL 12 rotation & auxiliary kernels in `qs_formats_hint_rot.qk.hpp` with guard bytes and edge cases.
fn testRotAuxAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = try validateHintTicket(bump.cap);

    // 2.1 qs_fmt_hint_fwht256_quant_i8_w4: BOTH codes & scales 0-ULP (normal, cancel, -0.0, NaN->qNaN, floor)
    {
        bump.reset();
        var p_w4 = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_fwht256_quant_i8_w4", .fast);
        defer p_w4.deinit();

        const M: usize = 5;
        const K: usize = 512;
        const n_blk = K / 256;
        const x = try alloc.alloc(f32, M * K);
        defer alloc.free(x);
        var prng = std.Random.DefaultPrng.init(0x12345);
        for (0..K) |k| x[k] = (prng.random().float(f32) - 0.5) * 4.0;
        for (0..256) |k| {
            x[1 * K + k] = @as(f32, @floatFromInt(@as(i32, @intCast(k)) - 128)) * 0.25;
            x[1 * K + 256 + k] = -x[1 * K + k];
        }
        for (0..K) |k| x[2 * K + k] = @bitCast(@as(u32, 0x8000_0000));
        for (0..K) |k| x[3 * K + k] = 1.0;
        x[3 * K + 17] = std.math.nan(f32);
        for (0..K) |k| x[4 * K + k] = 1.0e-30;

        const want_q = try alloc.alloc(i8, M * K);
        defer alloc.free(want_q);
        const want_s = try alloc.alloc(f32, M * n_blk);
        defer alloc.free(want_s);
        for (0..M) |m| for (0..n_blk) |g| {
            want_s[m * n_blk + g] = fwht256QuantCpuRef(x[m * K + g * 256 ..][0..256], g * 256, want_q[m * K + g * 256 ..][0..256]);
        };

        const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
        const d_q = try bump.allocGuarded(ctx.queue, alloc, M * K);
        const d_s = try bump.allocGuarded(ctx.queue, alloc, M * n_blk * 4);
        const params: QsHintRotParams = .{ .M = M, .K = K, .x_row_stride = K, .y_row_stride = K };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_w4);
        try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_q, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_s, 2);
        try enc.setBytes(@ptrCast(&params), @sizeOf(QsHintRotParams), 3);
        try enc.launchThreadgroups(ticket, .{ @intCast((M * n_blk + 3) / 4), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const got_q_all = try alloc.alloc(u8, M * K + GUARD_BYTES);
        defer alloc.free(got_q_all);
        const got_s_all = try alloc.alignedAlloc(u8, .of(f32), M * n_blk * 4 + GUARD_BYTES);
        defer alloc.free(got_s_all);
        try bump.arena.buf.copyToHost(ctx.queue, got_q_all, d_q);
        try bump.arena.buf.copyToHost(ctx.queue, got_s_all, d_s);
        try checkGuard(got_q_all, M * K, "fwht256_quant_i8_w4 q");
        try checkGuard(got_s_all, M * n_blk * 4, "fwht256_quant_i8_w4 s");

        const got_s = std.mem.bytesAsSlice(f32, got_s_all[0 .. M * n_blk * 4]);
        try expectF32BitsEqOrNan(got_s, want_s, "fwht256_quant_i8_w4 scales");
        if (!std.math.isNan(got_s[3 * n_blk + 0])) return error.NanScaleLost;
        const got_q: []const i8 = @ptrCast(got_q_all[0 .. M * K]);
        for (0..M) |m| for (0..n_blk) |g| {
            if (m == 3 and g == 0) continue;
            for (0..256) |k| {
                const idx = m * K + g * 256 + k;
                if (got_q[idx] != want_q[idx]) {
                    std.debug.print("FAIL fwht256_quant_i8_w4 q[{d},{d}]: got={d} want={d}\n", .{ m, g * 256 + k, got_q[idx], want_q[idx] });
                    return error.ParityMismatch;
                }
            }
        };
    }

    // 2.2 qs_fmt_hint_swiglu_fwht256_quant_i8_w4
    {
        bump.reset();
        var p_sw = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_swiglu_fwht256_quant_i8_w4", .fast);
        defer p_sw.deinit();
        const M: usize = 3;
        const K: usize = 512;
        const n_blk = K / 256;
        const gu = try alloc.alloc(f32, M * 2 * K);
        defer alloc.free(gu);
        var prng = std.Random.DefaultPrng.init(0x2201);
        for (gu) |*v| v.* = (prng.random().float(f32) - 0.5) * 4.0;
        gu[1 * 2 * K + 33] = std.math.nan(f32);

        const act = try alloc.alloc(f32, M * K);
        defer alloc.free(act);
        const want_q = try alloc.alloc(i8, M * K);
        defer alloc.free(want_q);
        const want_s = try alloc.alloc(f32, M * n_blk);
        defer alloc.free(want_s);
        for (0..M) |m| {
            for (0..K) |k| act[m * K + k] = siluCpuF32(gu[m * 2 * K + k]) * gu[m * 2 * K + K + k];
            for (0..n_blk) |g| want_s[m * n_blk + g] = fwht256QuantCpuRef(act[m * K + g * 256 ..][0..256], g * 256, want_q[m * K + g * 256 ..][0..256]);
        }

        const d_gu = try bump.upload(ctx.queue, std.mem.sliceAsBytes(gu));
        const d_q = try bump.allocGuarded(ctx.queue, alloc, M * K);
        const d_s = try bump.allocGuarded(ctx.queue, alloc, M * n_blk * 4);
        const params: QsHintRotParams = .{ .M = M, .K = K, .x_row_stride = 2 * K, .y_row_stride = K };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_sw);
        try enc.setBuffer(bump.arena.buf.raw, d_gu, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_q, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_s, 2);
        try enc.setBytes(@ptrCast(&params), @sizeOf(QsHintRotParams), 3);
        try enc.launchThreadgroups(ticket, .{ @intCast((M * n_blk + 3) / 4), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const gq_b = try alloc.alloc(u8, M * K + GUARD_BYTES);
        defer alloc.free(gq_b);
        const gs_b = try alloc.alignedAlloc(u8, .of(f32), M * n_blk * 4 + GUARD_BYTES);
        defer alloc.free(gs_b);
        try bump.arena.buf.copyToHost(ctx.queue, gq_b, d_q);
        try bump.arena.buf.copyToHost(ctx.queue, gs_b, d_s);
        try checkGuard(gq_b, M * K, "swiglu_fwht256_quant_i8_w4 q");
        try checkGuard(gs_b, M * n_blk * 4, "swiglu_fwht256_quant_i8_w4 s");
        try expectQuantClose(@ptrCast(gq_b[0 .. M * K]), std.mem.bytesAsSlice(f32, gs_b[0 .. M * n_blk * 4]), want_q, want_s, "swiglu_fwht256_quant_i8_w4");
    }

    // 2.3 qs_fmt_hint_scale_silu_fwht256_quant_i8
    {
        bump.reset();
        var p_ss = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_scale_silu_fwht256_quant_i8", .fast);
        defer p_ss.deinit();
        const M: usize = 3;
        const K: usize = 256;
        const x = try alloc.alloc(f32, M * K);
        defer alloc.free(x);
        var prng = std.Random.DefaultPrng.init(0x2202);
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 6.0;
        x[2 * K + 99] = std.math.nan(f32);

        const act = try alloc.alloc(f32, M * K);
        defer alloc.free(act);
        const want_q = try alloc.alloc(i8, M * K);
        defer alloc.free(want_q);
        const want_s = try alloc.alloc(f32, M);
        defer alloc.free(want_s);
        for (0..M) |m| {
            for (0..K) |k| act[m * K + k] = siluCpuF32(x[m * K + k] * 0.25);
            want_s[m] = fwht256QuantCpuRef(act[m * K ..][0..256], 0, want_q[m * K ..][0..256]);
        }

        const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
        const d_q = try bump.allocGuarded(ctx.queue, alloc, M * K);
        const d_s = try bump.allocGuarded(ctx.queue, alloc, M * 4);
        const params: QsHintRotParams = .{ .M = M, .K = K, .x_row_stride = K, .y_row_stride = K };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_ss);
        try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_q, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_s, 2);
        try enc.setBytes(@ptrCast(&params), @sizeOf(QsHintRotParams), 3);
        try enc.launchThreadgroups(ticket, .{ M, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const gq_b = try alloc.alloc(u8, M * K + GUARD_BYTES);
        defer alloc.free(gq_b);
        const gs_b = try alloc.alignedAlloc(u8, .of(f32), M * 4 + GUARD_BYTES);
        defer alloc.free(gs_b);
        try bump.arena.buf.copyToHost(ctx.queue, gq_b, d_q);
        try bump.arena.buf.copyToHost(ctx.queue, gs_b, d_s);
        try checkGuard(gq_b, M * K, "scale_silu_fwht256_quant_i8 q");
        try checkGuard(gs_b, M * 4, "scale_silu_fwht256_quant_i8 s");
        try expectQuantClose(@ptrCast(gq_b[0 .. M * K]), std.mem.bytesAsSlice(f32, gs_b[0 .. M * 4]), want_q, want_s, "scale_silu_fwht256_quant_i8");
    }

    // 2.4 qs_fmt_hint_gdn_norm_gate_fwht256_q8 (non-zero out_offset_elems, NaN block, codes + scales + guards)
    {
        bump.reset();
        var p_gn = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_gdn_norm_gate_fwht256_q8", .fast);
        defer p_gn.deinit();
        const B: usize = 2;
        const v_heads: usize = 4;
        const n_blk = v_heads / 2;
        const out_stride: usize = 1024;
        const out_off: usize = 256;
        const dim: usize = v_heads * 128;
        const eps: f32 = 1e-6;

        const out_in = try alloc.alloc(f32, B * out_stride);
        defer alloc.free(out_in);
        const ssm_norm = try alloc.alloc(f32, 128);
        defer alloc.free(ssm_norm);
        const z_in = try alloc.alloc(f32, B * dim);
        defer alloc.free(z_in);
        var prng = std.Random.DefaultPrng.init(0x2203);
        for (out_in) |*v| v.* = (prng.random().float(f32) - 0.5) * 3.0;
        for (ssm_norm) |*v| v.* = 0.5 + prng.random().float(f32);
        for (z_in) |*v| v.* = (prng.random().float(f32) - 0.5) * 4.0;
        z_in[1 * dim + 300] = std.math.nan(f32); // NaN in tok=1, blk=1

        const y_pre = try alloc.alloc(f32, B * dim);
        defer alloc.free(y_pre);
        const want_q = try alloc.alloc(i8, B * dim);
        defer alloc.free(want_q);
        const want_s = try alloc.alloc(f32, B * n_blk);
        defer alloc.free(want_s);
        for (0..B) |t| {
            for (0..v_heads) |h| {
                const src = out_in[t * out_stride + out_off + h * 128 ..][0..128];
                var sq: f64 = 0.0;
                for (src) |v| sq += @as(f64, v) * @as(f64, v);
                const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq / 128.0 + @as(f64, eps)));
                for (0..128) |d| {
                    y_pre[t * dim + h * 128 + d] = src[d] * inv_rms * ssm_norm[d] * sigmoidCpuF32(z_in[t * dim + h * 128 + d]);
                }
            }
            for (0..n_blk) |g| want_s[t * n_blk + g] = fwht256QuantCpuRef(y_pre[t * dim + g * 256 ..][0..256], g * 256, want_q[t * dim + g * 256 ..][0..256]);
        }

        const d_out = try bump.upload(ctx.queue, std.mem.sliceAsBytes(out_in));
        const d_norm = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_norm));
        const d_z = try bump.upload(ctx.queue, std.mem.sliceAsBytes(z_in));
        const d_q = try bump.allocGuarded(ctx.queue, alloc, B * dim);
        const d_s = try bump.allocGuarded(ctx.queue, alloc, B * n_blk * 4);
        const gp: QsHintGdnNormGateParams = .{
            .B = B,
            .v_heads = v_heads,
            .out_row_stride_elems = out_stride,
            .out_offset_elems = out_off,
            .z_row_stride_elems = dim,
            .dst_row_stride_elems = dim,
            .eps = eps,
        };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_gn);
        try enc.setBuffer(bump.arena.buf.raw, d_out, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_norm, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_z, 2);
        try enc.setBuffer(bump.arena.buf.raw, d_q, 3);
        try enc.setBuffer(bump.arena.buf.raw, d_s, 4);
        try enc.setBytes(@ptrCast(&gp), @sizeOf(QsHintGdnNormGateParams), 5);
        try enc.launchThreadgroups(ticket, .{ @intCast((B * n_blk + 3) / 4), 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const gq_b = try alloc.alloc(u8, B * dim + GUARD_BYTES);
        defer alloc.free(gq_b);
        const gs_b = try alloc.alignedAlloc(u8, .of(f32), B * n_blk * 4 + GUARD_BYTES);
        defer alloc.free(gs_b);
        try bump.arena.buf.copyToHost(ctx.queue, gq_b, d_q);
        try bump.arena.buf.copyToHost(ctx.queue, gs_b, d_s);
        try checkGuard(gq_b, B * dim, "gdn_norm_gate_fwht256_q8 q");
        try checkGuard(gs_b, B * n_blk * 4, "gdn_norm_gate_fwht256_q8 s");
        try expectQuantClose(@ptrCast(gq_b[0 .. B * dim]), std.mem.bytesAsSlice(f32, gs_b[0 .. B * n_blk * 4]), want_q, want_s, "gdn_norm_gate_fwht256_q8");
    }

    // 2.5 & 2.6 qs_fmt_hint_hc_comb_norm_f32 (has_shexp=0/1, write_norm=0/1) & qs_fmt_hint_hc_comb_norm_fwht256_q8 (0-ULP fused!)
    {
        var p_cn = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_hc_comb_norm_f32", .fast);
        defer p_cn.deinit();
        var p_cnq = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_hc_comb_norm_fwht256_q8", .fast);
        defer p_cnq.deinit();

        const B: usize = 2;
        const dim: usize = 2048;
        const total = B * 4 * dim;
        const eps: f32 = 1e-6;
        var prng = std.Random.DefaultPrng.init(0x2204);
        const res_init = try alloc.alloc(f32, total);
        defer alloc.free(res_init);
        const blk_out = try alloc.alloc(f32, B * dim);
        defer alloc.free(blk_out);
        const inject = try alloc.alloc(f32, B * 4);
        defer alloc.free(inject);
        const shexp_out = try alloc.alloc(f32, B * dim);
        defer alloc.free(shexp_out);
        const shexp_gate = try alloc.alloc(f32, B);
        defer alloc.free(shexp_gate);
        const norm_w = try alloc.alloc(f32, 4 * dim);
        defer alloc.free(norm_w);
        for (res_init) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
        for (blk_out) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
        for (inject) |*v| v.* = (prng.random().float(f32) - 0.5) * 4.0;
        for (shexp_out) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
        for (shexp_gate) |*v| v.* = (prng.random().float(f32) - 0.5) * 3.0;
        for (norm_w) |*v| v.* = 0.5 + prng.random().float(f32);

        for ([_]u32{ 0, 1 }) |has_shexp| {
            // Compute CPU reference for res_hc & out_xn
            const want_res = try alloc.alloc(f32, total);
            defer alloc.free(want_res);
            const want_xn = try alloc.alloc(f32, total);
            defer alloc.free(want_xn);
            for (0..B) |t| for (0..4) |c| {
                const w_inj = 2.0 * sigmoidCpuF32(inject[t * 4 + c] * 0.25);
                const w_sh = if (has_shexp != 0) sigmoidCpuF32(shexp_gate[t]) else 0.0;
                var sq: f64 = 0.0;
                for (0..dim) |d| {
                    var bo = blk_out[t * dim + d];
                    if (has_shexp != 0) bo = @mulAdd(f32, shexp_out[t * dim + d], w_sh, bo);
                    const u = @mulAdd(f32, bo, w_inj, res_init[(t * 4 + c) * dim + d]);
                    want_res[(t * 4 + c) * dim + d] = u;
                    sq += @as(f64, u) * @as(f64, u);
                }
                const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, dim) + @as(f64, eps)));
                for (0..dim) |d| {
                    want_xn[(t * 4 + c) * dim + d] = (want_res[(t * 4 + c) * dim + d] * norm_w[c * dim + d]) * inv_rms;
                }
            };

            // First test write_norm = 0: out_xn must remain untouched GUARD_BYTE!
            if (has_shexp == 0) {
                bump.reset();
                const d_res = try bump.allocGuarded(ctx.queue, alloc, total * 4);
                try bump.arena.buf.copyFromHost(ctx.queue, d_res, std.mem.sliceAsBytes(res_init));
                const d_bo = try bump.upload(ctx.queue, std.mem.sliceAsBytes(blk_out));
                const d_inj = try bump.upload(ctx.queue, std.mem.sliceAsBytes(inject));
                const d_so = try bump.upload(ctx.queue, std.mem.sliceAsBytes(shexp_out));
                const d_sg = try bump.upload(ctx.queue, std.mem.sliceAsBytes(shexp_gate));
                const d_nw = try bump.upload(ctx.queue, std.mem.sliceAsBytes(norm_w));
                const d_xn = try bump.allocGuarded(ctx.queue, alloc, total * 4);
                const hp: QsHintHcCombNormParams = .{
                    .B = B, .dim = dim, .inject_stride_elems = 4, .shexp_gate_stride_elems = 1,
                    .has_shexp = 0, .write_norm = 0, .eps = eps,
                };
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_cn);
                try enc.setBuffer(bump.arena.buf.raw, d_res, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_bo, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_inj, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_so, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_sg, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_nw, 5);
                try enc.setBuffer(bump.arena.buf.raw, d_xn, 6);
                try enc.setBytes(@ptrCast(&hp), @sizeOf(QsHintHcCombNormParams), 7);
                try enc.launchThreadgroups(ticket, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                const g_res = try alloc.alignedAlloc(u8, .of(f32), total * 4 + GUARD_BYTES);
                defer alloc.free(g_res);
                const g_xn = try alloc.alloc(u8, total * 4 + GUARD_BYTES);
                defer alloc.free(g_xn);
                try bump.arena.buf.copyToHost(ctx.queue, g_res, d_res);
                try bump.arena.buf.copyToHost(ctx.queue, g_xn, d_xn);
                try checkGuard(g_res, total * 4, "hc_comb_norm_f32 wn=0 res");
                try expectF32CloseOrNan(std.mem.bytesAsSlice(f32, g_res[0 .. total * 4]), want_res, 1e-5, 1e-5, "hc_comb_norm_f32 wn=0");
                for (g_xn) |b| if (b != GUARD_BYTE) return error.FailClosedViolated;
            }

            // Now test write_norm = 1 (f32) AND fused fwht256_q8 -> 0-ULP agreement between both + 0-ULP FWHT vs CPU!
            bump.reset();
            const d_res1 = try bump.allocGuarded(ctx.queue, alloc, total * 4);
            try bump.arena.buf.copyFromHost(ctx.queue, d_res1, std.mem.sliceAsBytes(res_init));
            const d_res2 = try bump.allocGuarded(ctx.queue, alloc, total * 4);
            try bump.arena.buf.copyFromHost(ctx.queue, d_res2, std.mem.sliceAsBytes(res_init));
            const d_bo = try bump.upload(ctx.queue, std.mem.sliceAsBytes(blk_out));
            const d_inj = try bump.upload(ctx.queue, std.mem.sliceAsBytes(inject));
            const d_so = try bump.upload(ctx.queue, std.mem.sliceAsBytes(shexp_out));
            const d_sg = try bump.upload(ctx.queue, std.mem.sliceAsBytes(shexp_gate));
            const d_nw = try bump.upload(ctx.queue, std.mem.sliceAsBytes(norm_w));
            const d_xn1 = try bump.allocGuarded(ctx.queue, alloc, total * 4);
            const d_xn2 = try bump.allocGuarded(ctx.queue, alloc, total * 4);
            const d_rq = try bump.allocGuarded(ctx.queue, alloc, total);
            const d_rs = try bump.allocGuarded(ctx.queue, alloc, B * 32 * 4);
            const hp: QsHintHcCombNormParams = .{
                .B = B, .dim = dim, .inject_stride_elems = 4, .shexp_gate_stride_elems = 1,
                .has_shexp = has_shexp, .write_norm = 1, .eps = eps,
            };
            var cb = try ctx.beginCommandBuffer(true);
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_cn);
                try enc.setBuffer(bump.arena.buf.raw, d_res1, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_bo, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_inj, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_so, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_sg, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_nw, 5);
                try enc.setBuffer(bump.arena.buf.raw, d_xn1, 6);
                try enc.setBytes(@ptrCast(&hp), @sizeOf(QsHintHcCombNormParams), 7);
                try enc.launchThreadgroups(ticket, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
            }
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_cnq);
                try enc.setBuffer(bump.arena.buf.raw, d_res2, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_bo, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_inj, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_so, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_sg, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_nw, 5);
                try enc.setBuffer(bump.arena.buf.raw, d_xn2, 6);
                try enc.setBuffer(bump.arena.buf.raw, d_rq, 7);
                try enc.setBuffer(bump.arena.buf.raw, d_rs, 8);
                try enc.setBytes(@ptrCast(&hp), @sizeOf(QsHintHcCombNormParams), 9);
                try enc.launchThreadgroups(ticket, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
            }
            _ = try cb.commitAndWait();

            const gr1 = try alloc.alignedAlloc(u8, .of(f32), total * 4 + GUARD_BYTES);
            defer alloc.free(gr1);
            const gr2 = try alloc.alignedAlloc(u8, .of(f32), total * 4 + GUARD_BYTES);
            defer alloc.free(gr2);
            const gx1 = try alloc.alignedAlloc(u8, .of(f32), total * 4 + GUARD_BYTES);
            defer alloc.free(gx1);
            const gx2 = try alloc.alignedAlloc(u8, .of(f32), total * 4 + GUARD_BYTES);
            defer alloc.free(gx2);
            const gq = try alloc.alloc(u8, total + GUARD_BYTES);
            defer alloc.free(gq);
            const gs = try alloc.alignedAlloc(u8, .of(f32), B * 32 * 4 + GUARD_BYTES);
            defer alloc.free(gs);
            try bump.arena.buf.copyToHost(ctx.queue, gr1, d_res1);
            try bump.arena.buf.copyToHost(ctx.queue, gr2, d_res2);
            try bump.arena.buf.copyToHost(ctx.queue, gx1, d_xn1);
            try bump.arena.buf.copyToHost(ctx.queue, gx2, d_xn2);
            try bump.arena.buf.copyToHost(ctx.queue, gq, d_rq);
            try bump.arena.buf.copyToHost(ctx.queue, gs, d_rs);
            try checkGuard(gr1, total * 4, "hc_comb_norm_f32 res");
            try checkGuard(gr2, total * 4, "hc_comb_norm_fwht256_q8 res");
            try checkGuard(gx1, total * 4, "hc_comb_norm_f32 xn");
            try checkGuard(gx2, total * 4, "hc_comb_norm_fwht256_q8 xn");
            try checkGuard(gq, total, "hc_comb_norm_fwht256_q8 rot_q");
            try checkGuard(gs, B * 32 * 4, "hc_comb_norm_fwht256_q8 rot_s");

            const r1 = std.mem.bytesAsSlice(f32, gr1[0 .. total * 4]);
            const r2 = std.mem.bytesAsSlice(f32, gr2[0 .. total * 4]);
            const x1 = std.mem.bytesAsSlice(f32, gx1[0 .. total * 4]);
            const x2 = std.mem.bytesAsSlice(f32, gx2[0 .. total * 4]);
            try expectF32CloseOrNan(r1, want_res, 1e-5, 1e-5, "hc_comb_norm res");
            try expectF32CloseOrNan(x1, want_xn, 1e-5, 1e-5, "hc_comb_norm xn");
            try expectF32BitsEq(r1, r2, "hc_comb_norm f32==q8 res");
            try expectF32BitsEq(x1, x2, "hc_comb_norm f32==q8 xn");

            // Exact 0-ULP FWHT-256 + B256F quant of `x2` (viewed as `[B, 8192]`)!
            const want_rq = try alloc.alloc(i8, total);
            defer alloc.free(want_rq);
            const want_rs = try alloc.alloc(f32, B * 32);
            defer alloc.free(want_rs);
            for (0..B) |t| for (0..32) |g| {
                want_rs[t * 32 + g] = fwht256QuantCpuRef(x2[t * 8192 + g * 256 ..][0..256], g * 256, want_rq[t * 8192 + g * 256 ..][0..256]);
            };
            try expectF32BitsEq(std.mem.bytesAsSlice(f32, gs[0 .. B * 32 * 4]), want_rs, "hc_comb_norm_fwht256_q8 rot_s");
            const got_rq: []const i8 = @ptrCast(gq[0..total]);
            if (!std.mem.eql(i8, got_rq, want_rq)) return error.ParityMismatch;
        }
    }

    // 2.7 qs_fmt_hint_inject_f32 (B=1,4, M=4, K=8192, B=1==B=4 + CPU ref + guard)
    {
        var p_inj = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_inject_f32", .fast);
        defer p_inj.deinit();
        const M: usize = 4;
        const K: usize = 8192;
        var prng = std.Random.DefaultPrng.init(0x2205);
        const w = try alloc.alloc(f32, M * K);
        defer alloc.free(w);
        const x = try alloc.alloc(f32, 4 * K);
        defer alloc.free(x);
        for (w) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.1;
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;

        bump.reset();
        const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w));
        const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
        const d_y1 = try bump.allocGuarded(ctx.queue, alloc, M * 4);
        const d_y4 = try bump.allocGuarded(ctx.queue, alloc, 4 * M * 4);
        const p1: QsHintGemmF32Params = .{ .B = 1, .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
        const p4: QsHintGemmF32Params = .{ .B = 4, .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
        var cb = try ctx.beginCommandBuffer(true);
        for ([_]struct { dy: usize, gp: QsHintGemmF32Params }{ .{ .dy = d_y1, .gp = p1 }, .{ .dy = d_y4, .gp = p4 } }) |run| {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_inj);
            try enc.setBuffer(bump.arena.buf.raw, run.dy, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
            try enc.setBytes(@ptrCast(&run.gp), @sizeOf(QsHintGemmF32Params), 3);
            try enc.launchThreadgroups(ticket, .{ run.gp.B, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();

        const g1 = try alloc.alignedAlloc(u8, .of(f32), M * 4 + GUARD_BYTES);
        defer alloc.free(g1);
        const g4 = try alloc.alignedAlloc(u8, .of(f32), 4 * M * 4 + GUARD_BYTES);
        defer alloc.free(g4);
        try bump.arena.buf.copyToHost(ctx.queue, g1, d_y1);
        try bump.arena.buf.copyToHost(ctx.queue, g4, d_y4);
        try checkGuard(g1, M * 4, "inject_f32 B=1");
        try checkGuard(g4, 4 * M * 4, "inject_f32 B=4");
        const s1 = std.mem.bytesAsSlice(f32, g1[0 .. M * 4]);
        const s4 = std.mem.bytesAsSlice(f32, g4[0 .. 4 * M * 4]);
        try expectF32BitsEq(s1, s4[0..M], "inject_f32 B=1==B=4");
        const want = try alloc.alloc(f32, 4 * M);
        defer alloc.free(want);
        for (0..4) |b| for (0..M) |m| {
            var acc: f64 = 0.0;
            for (0..K) |k| acc += @as(f64, w[m * K + k]) * @as(f64, x[b * K + k]);
            want[b * M + m] = @floatCast(acc);
        };
        try expectF32CloseOrNan(s4, want, 1e-4, 1e-4, "inject_f32");
    }

    // 2.8 qs_fmt_hint_gemm_f32_f32 (B=1,4,9, M=8, K=256, B=1==B=9[0] + CPU ref + guard)
    {
        var p_gf = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_gemm_f32_f32", .fast);
        defer p_gf.deinit();
        const M: usize = 8;
        const K: usize = 256;
        var prng = std.Random.DefaultPrng.init(0x2206);
        const w = try alloc.alloc(f32, M * K);
        defer alloc.free(w);
        const x = try alloc.alloc(f32, 9 * K);
        defer alloc.free(x);
        for (w) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;

        var row0_b1: [M]f32 = undefined;
        for ([_]usize{ 1, 4, 9 }) |B| {
            bump.reset();
            const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w));
            const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x[0 .. B * K]));
            const d_y = try bump.allocGuarded(ctx.queue, alloc, B * M * 4);
            const gp: QsHintGemmF32Params = .{ .B = @intCast(B), .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
            const gx: u32 = @intCast(M * ((B + 7) / 8));
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_gf);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
            try enc.setBytes(@ptrCast(&gp), @sizeOf(QsHintGemmF32Params), 3);
            try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const gb = try alloc.alignedAlloc(u8, .of(f32), B * M * 4 + GUARD_BYTES);
            defer alloc.free(gb);
            try bump.arena.buf.copyToHost(ctx.queue, gb, d_y);
            try checkGuard(gb, B * M * 4, "gemm_f32_f32");
            const got = std.mem.bytesAsSlice(f32, gb[0 .. B * M * 4]);
            if (B == 1) @memcpy(&row0_b1, got[0..M]) else try expectF32BitsEq(got[0..M], &row0_b1, "gemm_f32_f32 B=1==B");
            const want = try alloc.alloc(f32, B * M);
            defer alloc.free(want);
            for (0..B) |b| for (0..M) |m| {
                var acc: f64 = 0.0;
                for (0..K) |k| acc += @as(f64, w[m * K + k]) * @as(f64, x[b * K + k]);
                want[b * M + m] = @floatCast(acc);
            };
            try expectF32CloseOrNan(got, want, 1e-4, 1e-4, "gemm_f32_f32");
        }
    }

    // 2.9 qs_fmt_hint_gemm_f32_tall (B=1,17, M=64, K=256, B=1==B=17[0] + CPU ref + guard)
    {
        var p_gt = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_gemm_f32_tall", .fast);
        defer p_gt.deinit();
        const M: usize = 64;
        const K: usize = 256;
        var prng = std.Random.DefaultPrng.init(0x2207);
        const w = try alloc.alloc(f32, M * K);
        defer alloc.free(w);
        const x = try alloc.alloc(f32, 17 * K);
        defer alloc.free(x);
        for (w) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;

        var row0_b1: [M]f32 = undefined;
        for ([_]usize{ 1, 17 }) |B| {
            bump.reset();
            const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w));
            const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x[0 .. B * K]));
            const d_y = try bump.allocGuarded(ctx.queue, alloc, B * M * 4);
            const gp: QsHintGemmF32Params = .{ .B = @intCast(B), .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
            const gx: u32 = @intCast(((B + 7) / 8) * ((M + 31) / 32));
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_gt);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
            try enc.setBytes(@ptrCast(&gp), @sizeOf(QsHintGemmF32Params), 3);
            try enc.launchThreadgroups(ticket, .{ gx, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const gb = try alloc.alignedAlloc(u8, .of(f32), B * M * 4 + GUARD_BYTES);
            defer alloc.free(gb);
            try bump.arena.buf.copyToHost(ctx.queue, gb, d_y);
            try checkGuard(gb, B * M * 4, "gemm_f32_tall");
            const got = std.mem.bytesAsSlice(f32, gb[0 .. B * M * 4]);
            if (B == 1) @memcpy(&row0_b1, got[0..M]) else try expectF32BitsEq(got[0..M], &row0_b1, "gemm_f32_tall B=1==B=17");
            const want = try alloc.alloc(f32, B * M);
            defer alloc.free(want);
            for (0..B) |b| for (0..M) |m| {
                var acc: f32 = 0.0;
                for (0..K) |k| acc = @mulAdd(f32, x[b * K + k], w[m * K + k], acc);
                want[b * M + m] = acc;
            };
            try expectF32BitsEq(got, want, "gemm_f32_tall");
        }
    }

    // 2.10 qs_fmt_hint_router_bf16_m4 (B=1==B=4 0-ULP + CPU ref + guard)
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
        for (w_bf16) |*v| {
            const f: f32 = (prng.random().float(f32) - 0.5) * 0.5;
            v.* = @intCast(@as(u32, @bitCast(f)) >> 16);
        }
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;

        bump.reset();
        const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_bf16));
        const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
        const d_y1 = try bump.allocGuarded(ctx.queue, alloc, M * 4);
        const d_y4 = try bump.allocGuarded(ctx.queue, alloc, 4 * M * 4);
        const rp1: QsHintGemmF32Params = .{ .B = 1, .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
        const rp4: QsHintGemmF32Params = .{ .B = 4, .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
        var cb = try ctx.beginCommandBuffer(true);
        for ([_]struct { dy: usize, rp: QsHintGemmF32Params }{ .{ .dy = d_y1, .rp = rp1 }, .{ .dy = d_y4, .rp = rp4 } }) |run| {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_rtr);
            try enc.setBuffer(bump.arena.buf.raw, run.dy, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
            try enc.setBytes(@ptrCast(&run.rp), @sizeOf(QsHintGemmF32Params), 3);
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

    // 2.11 qs_fmt_hint_mtp_eh_add_f32 (M=1,4, dim=256, 0-ULP + guard)
    {
        var p_eh = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_mtp_eh_add_f32", .fast);
        defer p_eh.deinit();
        const dim: usize = 256;
        var prng = std.Random.DefaultPrng.init(0x2208);
        for ([_]usize{ 1, 4 }) |M| {
            const ep = try alloc.alloc(f32, M * dim);
            defer alloc.free(ep);
            const hp = try alloc.alloc(f32, M * 4 * dim);
            defer alloc.free(hp);
            const want = try alloc.alloc(f32, M * 4 * dim);
            defer alloc.free(want);
            for (ep) |*v| v.* = (prng.random().float(f32) - 0.5) * 4.0;
            for (hp) |*v| v.* = (prng.random().float(f32) - 0.5) * 4.0;
            for (0..M) |m| for (0..4) |c| for (0..dim) |d| {
                want[(m * 4 + c) * dim + d] = hp[(m * 4 + c) * dim + d] + ep[m * dim + d];
            };
            bump.reset();
            const d_ep = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ep));
            const d_hp = try bump.upload(ctx.queue, std.mem.sliceAsBytes(hp));
            const d_out = try bump.allocGuarded(ctx.queue, alloc, M * 4 * dim * 4);
            const mp: QsHintMtpEhAddParams = .{ .M = @intCast(M), .dim = dim };
            const total4 = M * 4 * (dim / 4);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_eh);
            try enc.setBuffer(bump.arena.buf.raw, d_ep, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_hp, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_out, 2);
            try enc.setBytes(@ptrCast(&mp), @sizeOf(QsHintMtpEhAddParams), 3);
            try enc.launchThreadgroups(ticket, .{ @intCast((total4 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            const gb = try alloc.alignedAlloc(u8, .of(f32), M * 4 * dim * 4 + GUARD_BYTES);
            defer alloc.free(gb);
            try bump.arena.buf.copyToHost(ctx.queue, gb, d_out);
            try checkGuard(gb, M * 4 * dim * 4, "mtp_eh_add_f32");
            try expectF32BitsEq(std.mem.bytesAsSlice(f32, gb[0 .. M * 4 * dim * 4]), want, "mtp_eh_add_f32");
        }
    }

    // 2.12 qs_fmt_hint_embed_bf16_idx_f32 (valid token + negative & >=vocab_limit clamp to row 0, 0-ULP + guard)
    {
        var p_emb = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_embed_bf16_idx_f32", .fast);
        defer p_emb.deinit();
        const vocab: usize = 32;
        const dim: usize = 300; // non-multiple of 256 tail
        var prng = std.Random.DefaultPrng.init(0x2209);
        const emb = try alloc.alloc(u16, vocab * dim);
        defer alloc.free(emb);
        for (emb) |*v| {
            const f: f32 = (prng.random().float(f32) - 0.5) * 4.0;
            v.* = @intCast(@as(u32, @bitCast(f)) >> 16);
        }
        for ([_]struct { raw: i32, exp_row: usize }{
            .{ .raw = 17, .exp_row = 17 },
            .{ .raw = -5, .exp_row = 0 },
            .{ .raw = @intCast(vocab), .exp_row = 0 },
        }) |tc| {
            var tok = [1]i32{tc.raw};
            bump.reset();
            const d_out = try bump.allocGuarded(ctx.queue, alloc, dim * 4);
            const d_emb = try bump.upload(ctx.queue, std.mem.sliceAsBytes(emb));
            const d_tok = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&tok));
            const ep: QsHintEmbedIdxParams = .{ .vocab_limit = vocab, .dim = dim };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_emb);
            try enc.setBuffer(bump.arena.buf.raw, d_out, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_emb, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_tok, 2);
            try enc.setBytes(@ptrCast(&ep), @sizeOf(QsHintEmbedIdxParams), 3);
            try enc.launchThreadgroups(ticket, .{ (dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            const gb = try alloc.alignedAlloc(u8, .of(f32), dim * 4 + GUARD_BYTES);
            defer alloc.free(gb);
            try bump.arena.buf.copyToHost(ctx.queue, gb, d_out);
            try checkGuard(gb, dim * 4, "embed_bf16_idx_f32");
            const want = try alloc.alloc(f32, dim);
            defer alloc.free(want);
            for (0..dim) |d| want[d] = @bitCast(@as(u32, emb[tc.exp_row * dim + d]) << 16);
            try expectF32BitsEq(std.mem.bytesAsSlice(f32, gb[0 .. dim * 4]), want, "embed_bf16_idx_f32");
        }
    }

    std.debug.print("PASS [2/8] ALL 12 rotation & auxiliary kernels (codes+scales, NaN, guards, 0-ULP)!\n", .{});
}

/// [3/8] ALL 14 W8A8 dense GEMV + S4 draft kernels (`m1`, `f32`, `k64` x HINT4/5/6/8 + S4 pack/draft + _m1 M=2 refusal).
fn testGemvQ8All(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = try validateHintTicket(bump.cap);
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
        @memset(xq[1 * K ..][0..K], 0);
        xs[2 * n_blk + 1] = std.math.nan(f32);

        const ws_row = try alloc.alloc(f32, n_blk);
        defer alloc.free(ws_row);
        const want_seq = try alloc.alloc(f32, max_m * N);
        defer alloc.free(want_seq);
        const want_k64 = try alloc.alloc(f32, max_m * N);
        defer alloc.free(want_k64);
        for (0..N) |n| {
            for (0..n_blk) |g| ws_row[g] = ws[g * N + n];
            for (0..max_m) |m| {
                want_seq[m * N + n] = wmmaI8RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[n * K ..][0..K], ws_row, K);
                want_k64[m * N + n] = k64RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[n * K ..][0..K], ws_row, K);
            }
        }

        const variants = [_]struct { suffix: []const u8, ms: []const usize, tg: u32, rows_per_wg: usize, is_k64: bool }{
            .{ .suffix = "_m1", .ms = &.{1}, .tg = 32, .rows_per_wg = 2, .is_k64 = false },
            .{ .suffix = "_f32", .ms = &.{ 1, 4, 8 }, .tg = 128, .rows_per_wg = 8, .is_k64 = false },
            .{ .suffix = "_k64", .ms = &.{ 1, 4, 8 }, .tg = 64, .rows_per_wg = 1, .is_k64 = true },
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
                const want = if (v.is_k64) want_k64[0 .. M * N] else want_seq[0 .. M * N];
                try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. M * N * 4]), want, kname);
            }
        }

        // Fail-closed: _m1 must refuse M=2 without touching output buffer!
        {
            var nb: [64]u8 = undefined;
            const kname = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_gemv_q8_b{d}_m1", .{bits}, 0);
            var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
            defer pso.deinit();
            bump.reset();
            const d_a = try bump.alloc(2 * 256 * 4);
            const d_b = try bump.alloc(64 * 256);
            const d_y = try bump.allocGuarded(ctx.queue, alloc, 2 * 64 * 4);
            const gp: QsRdnaHintGemvParams = .{ .M = 2, .N = 64, .K = 256, .x_stride = 256, .y_stride = 64, .y_col_off = 0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, pso);
            try enc.setBuffer(bump.arena.buf.raw, d_a, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_a, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_b, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_b, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_a, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 5);
            try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintGemvParams), 6);
            try enc.launchThreadgroups(ticket, .{ 32, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            const got_b = try alloc.alloc(u8, 2 * 64 * 4 + GUARD_BYTES);
            defer alloc.free(got_b);
            try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
            for (got_b) |b| if (b != GUARD_BYTE) return error.FailClosedViolated;
        }
    }

    // S4 draft LM-head pack + m1 (0-ULP vs CPU ref + guard)
    {
        var p_pack = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_pack_lmh_s4", .fast);
        defer p_pack.deinit();
        var p_draft = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_lmh_draft_s4_m1", .fast);
        defer p_draft.deinit();
        const N_s4: usize = 67;
        const src_n: usize = 100;
        const K_s4: usize = 512;
        const n_blk_s4 = K_s4 / 256;
        var prng = std.Random.DefaultPrng.init(0xE800);
        const w_q8 = try alloc.alloc(i8, src_n * K_s4);
        defer alloc.free(w_q8);
        const w_s8 = try alloc.alloc(f32, n_blk_s4 * src_n);
        defer alloc.free(w_s8);
        const x_q = try alloc.alloc(i8, K_s4);
        defer alloc.free(x_q);
        const x_s = try alloc.alloc(f32, n_blk_s4);
        defer alloc.free(x_s);
        for (w_q8) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        for (w_s8) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;
        for (x_q) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        for (x_s) |*v| v.* = 0.02 + prng.random().float(f32) * 0.03;

        bump.reset();
        const d_wq8 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_q8));
        const d_ws8 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_s8));
        const d_wq4 = try bump.allocGuarded(ctx.queue, alloc, N_s4 * (K_s4 / 2));
        const d_ws4 = try bump.allocGuarded(ctx.queue, alloc, n_blk_s4 * N_s4 * 4);
        const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x_q));
        const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x_s));
        const d_y = try bump.allocGuarded(ctx.queue, alloc, N_s4 * 4);
        const lp: QsRdnaHintLmhS4Params = .{ .N = N_s4, .K = K_s4, .src_n = src_n };
        var cb = try ctx.beginCommandBuffer(true);
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_pack);
            try enc.setBuffer(bump.arena.buf.raw, d_wq8, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_ws8, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_wq4, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_ws4, 3);
            try enc.setBytes(@ptrCast(&lp), @sizeOf(QsRdnaHintLmhS4Params), 4);
            try enc.launchThreadgroups(ticket, .{ N_s4, 1, 1 }, .{ 128, 1, 1 });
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
            try enc.setBytes(@ptrCast(&lp), @sizeOf(QsRdnaHintLmhS4Params), 5);
            try enc.launchThreadgroups(ticket, .{ (N_s4 + 1) / 2, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();

        const gq4 = try alloc.alloc(u8, N_s4 * (K_s4 / 2) + GUARD_BYTES);
        defer alloc.free(gq4);
        const gs4 = try alloc.alloc(u8, n_blk_s4 * N_s4 * 4 + GUARD_BYTES);
        defer alloc.free(gs4);
        const got_b = try alloc.alignedAlloc(u8, .of(f32), N_s4 * 4 + GUARD_BYTES);
        defer alloc.free(got_b);
        try bump.arena.buf.copyToHost(ctx.queue, gq4, d_wq4);
        try bump.arena.buf.copyToHost(ctx.queue, gs4, d_ws4);
        try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
        try checkGuard(gq4, N_s4 * (K_s4 / 2), "pack_lmh_s4 q4");
        try checkGuard(gs4, n_blk_s4 * N_s4 * 4, "pack_lmh_s4 s4");
        try checkGuard(got_b, N_s4 * 4, "lmh_draft_s4_m1");
        const got = std.mem.bytesAsSlice(f32, got_b[0 .. N_s4 * 4]);
        for (0..N_s4) |n| {
            var acc: f32 = 0.0;
            for (0..n_blk_s4) |g| {
                var dot: i32 = 0;
                for (0..256) |kk| {
                    const iv: i32 = w_q8[n * K_s4 + g * 256 + kk];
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

    std.debug.print("PASS [3/8] ALL 14 W8A8 dense GEMV + S4 draft kernels (m1/f32/k64 x HINT4..8, -0/NaN/M=2 refusal/guard) 0-ULP!\n", .{});
}

/// [4/8] ALL 16 HC up-mix kernels (`hc_up_mix_q8_b{4,5,6,8}_{m1,m4,f32}` + WMMA `hc_up_mix_b{4,5,6,8}_i8`)
///       verified against CPU reference on ALL rows + 0-ULP cross-kernel identity + `_m1` M=2 refusal + guards!
fn testHcUpMixAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = try validateHintTicket(bump.cap);
    const dim: usize = 128; // 2 tiles of 64
    const max_m: usize = 65; // >1 WMMA tile (64) to exercise partial tile

    for ([_]u8{ 4, 5, 6, 8 }) |bits| {
        const pw = try buildRandomPackedWeight(alloc, bits, 4 * dim, 256, 0xE500 + @as(u64, bits));
        defer pw.deinit(alloc);
        var prng = std.Random.DefaultPrng.init(0xE600 + @as(u64, bits));
        const ws = try alloc.alloc(f32, 4 * dim);
        defer alloc.free(ws);
        const xn = try alloc.alloc(f32, max_m * 4 * dim);
        defer alloc.free(xn);
        const xq = try alloc.alloc(i8, max_m * 256);
        defer alloc.free(xq);
        const xs = try alloc.alloc(f32, max_m);
        defer alloc.free(xs);
        for (ws) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;
        for (xn) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
        for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        for (xs) |*v| v.* = 0.02 + prng.random().float(f32) * 0.03;

        const want = try alloc.alloc(f32, max_m * dim);
        defer alloc.free(want);
        for (0..max_m) |m| for (0..dim) |n| {
            want[m * dim + n] = hcUpMixCpuRef(xq[m * 256 ..][0..256], xs[m], pw.decoded_i8, ws, xn[m * 4 * dim ..][0 .. 4 * dim], dim, n);
        };

        var nb1: [64]u8 = undefined;
        var nb4: [64]u8 = undefined;
        var nbf: [64]u8 = undefined;
        var nbw: [64]u8 = undefined;
        const n1 = try std.fmt.bufPrintSentinel(&nb1, "qs_rdna_hint_hc_up_mix_q8_b{d}_m1", .{bits}, 0);
        const n4 = try std.fmt.bufPrintSentinel(&nb4, "qs_rdna_hint_hc_up_mix_q8_b{d}_m4", .{bits}, 0);
        const nf = try std.fmt.bufPrintSentinel(&nbf, "qs_rdna_hint_hc_up_mix_q8_b{d}_f32", .{bits}, 0);
        const nw = try std.fmt.bufPrintSentinel(&nbw, "qs_rdna_hint_hc_up_mix_b{d}_i8", .{bits}, 0);
        var p1 = try ctx.dev.compileKernel(.hsaco, hsaco, n1, .fast);
        defer p1.deinit();
        var p4 = try ctx.dev.compileKernel(.hsaco, hsaco, n4, .fast);
        defer p4.deinit();
        var pf = try ctx.dev.compileKernel(.hsaco, hsaco, nf, .fast);
        defer pf.deinit();
        var pw_k = try ctx.dev.compileKernel(.hsaco, hsaco, nw, .fast);
        defer pw_k.deinit();

        bump.reset();
        const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq));
        const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs));
        const d_wq = try bump.upload(ctx.queue, pw.codes);
        const d_wm = try bump.upload(ctx.queue, pw.mscales);
        const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
        const d_xn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xn));
        const d_y1 = try bump.allocGuarded(ctx.queue, alloc, dim * 4);
        const d_y4 = try bump.allocGuarded(ctx.queue, alloc, 4 * dim * 4);
        const d_yf8 = try bump.allocGuarded(ctx.queue, alloc, 8 * dim * 4);
        const d_yw1 = try bump.allocGuarded(ctx.queue, alloc, dim * 4);
        const d_yw65 = try bump.allocGuarded(ctx.queue, alloc, max_m * dim * 4);
        const d_y1_bad = try bump.allocGuarded(ctx.queue, alloc, 2 * dim * 4);

        const hp1: QsRdnaHintHcUpMixParams = .{ .M = 1, .dim = dim };
        const hp2: QsRdnaHintHcUpMixParams = .{ .M = 2, .dim = dim };
        const hp4: QsRdnaHintHcUpMixParams = .{ .M = 4, .dim = dim };
        const hp8: QsRdnaHintHcUpMixParams = .{ .M = 8, .dim = dim };
        const hp65: QsRdnaHintHcUpMixParams = .{ .M = max_m, .dim = dim };

        const launchHc = struct {
            fn go(
                cb: *qs.CommandBuffer,
                tk: op_contract.DispatchTicket,
                b: *ArenaBump,
                pso: qs.Pipeline,
                dxq: usize,
                dxs: usize,
                dwq: usize,
                dwm: usize,
                dws: usize,
                dxn: usize,
                dy: usize,
                hp: QsRdnaHintHcUpMixParams,
                gx: u32,
                tg: u32,
            ) !void {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(tk, pso);
                try enc.setBuffer(b.arena.buf.raw, dxq, 0);
                try enc.setBuffer(b.arena.buf.raw, dxs, 1);
                try enc.setBuffer(b.arena.buf.raw, dwq, 2);
                try enc.setBuffer(b.arena.buf.raw, dwm, 3);
                try enc.setBuffer(b.arena.buf.raw, dws, 4);
                try enc.setBuffer(b.arena.buf.raw, dxn, 5);
                try enc.setBuffer(b.arena.buf.raw, dy, 6);
                try enc.setBytes(@ptrCast(&hp), @sizeOf(QsRdnaHintHcUpMixParams), 7);
                try enc.launchThreadgroups(tk, .{ gx, 1, 1 }, .{ tg, 1, 1 });
                enc.end();
            }
        }.go;

        var cb = try ctx.beginCommandBuffer(true);
        try launchHc(&cb, ticket, bump, p1, d_xq, d_xs, d_wq, d_wm, d_ws, d_xn, d_y1, hp1, dim / 2, 32);
        try launchHc(&cb, ticket, bump, p1, d_xq, d_xs, d_wq, d_wm, d_ws, d_xn, d_y1_bad, hp2, dim / 2, 32); // M=2 refusal
        try launchHc(&cb, ticket, bump, p4, d_xq, d_xs, d_wq, d_wm, d_ws, d_xn, d_y4, hp4, dim / 2, 32);
        try launchHc(&cb, ticket, bump, pf, d_xq, d_xs, d_wq, d_wm, d_ws, d_xn, d_yf8, hp8, dim / 8, 128);
        try launchHc(&cb, ticket, bump, pw_k, d_xq, d_xs, d_wq, d_wm, d_ws, d_xn, d_yw1, hp1, (dim / 64), 128);
        try launchHc(&cb, ticket, bump, pw_k, d_xq, d_xs, d_wq, d_wm, d_ws, d_xn, d_yw65, hp65, @intCast(((max_m + 63) / 64) * (dim / 64)), 128);
        _ = try cb.commitAndWait();

        const g1 = try alloc.alignedAlloc(u8, .of(f32), dim * 4 + GUARD_BYTES);
        defer alloc.free(g1);
        const g4 = try alloc.alignedAlloc(u8, .of(f32), 4 * dim * 4 + GUARD_BYTES);
        defer alloc.free(g4);
        const gf8 = try alloc.alignedAlloc(u8, .of(f32), 8 * dim * 4 + GUARD_BYTES);
        defer alloc.free(gf8);
        const gw1 = try alloc.alignedAlloc(u8, .of(f32), dim * 4 + GUARD_BYTES);
        defer alloc.free(gw1);
        const gw65 = try alloc.alignedAlloc(u8, .of(f32), max_m * dim * 4 + GUARD_BYTES);
        defer alloc.free(gw65);
        const gbad = try alloc.alloc(u8, 2 * dim * 4 + GUARD_BYTES);
        defer alloc.free(gbad);
        try bump.arena.buf.copyToHost(ctx.queue, g1, d_y1);
        try bump.arena.buf.copyToHost(ctx.queue, g4, d_y4);
        try bump.arena.buf.copyToHost(ctx.queue, gf8, d_yf8);
        try bump.arena.buf.copyToHost(ctx.queue, gw1, d_yw1);
        try bump.arena.buf.copyToHost(ctx.queue, gw65, d_yw65);
        try bump.arena.buf.copyToHost(ctx.queue, gbad, d_y1_bad);

        try checkGuard(g1, dim * 4, n1);
        try checkGuard(g4, 4 * dim * 4, n4);
        try checkGuard(gf8, 8 * dim * 4, nf);
        try checkGuard(gw1, dim * 4, nw);
        try checkGuard(gw65, max_m * dim * 4, nw);
        for (gbad) |b| if (b != GUARD_BYTE) return error.FailClosedViolated;

        const s1 = std.mem.bytesAsSlice(f32, g1[0 .. dim * 4]);
        const s4 = std.mem.bytesAsSlice(f32, g4[0 .. 4 * dim * 4]);
        const sf8 = std.mem.bytesAsSlice(f32, gf8[0 .. 8 * dim * 4]);
        const sw1 = std.mem.bytesAsSlice(f32, gw1[0 .. dim * 4]);
        const sw65 = std.mem.bytesAsSlice(f32, gw65[0 .. max_m * dim * 4]);

        // Every single row verified against CPU ref + 0-ULP identity across m1, m4, f32, and WMMA!
        try expectF32CloseOrNan(s4, want[0 .. 4 * dim], 1e-5, 1e-5, n4);
        try expectF32CloseOrNan(sf8, want[0 .. 8 * dim], 1e-5, 1e-5, nf);
        try expectF32CloseOrNan(sw65, want, 1e-5, 1e-5, nw);
        try expectF32BitsEq(s1, s4[0..dim], "hc_up_mix m1==m4[0]");
        try expectF32BitsEq(s4, sf8[0 .. 4 * dim], "hc_up_mix m4==f32[0..4]");
        try expectF32BitsEq(s1, sw1, "hc_up_mix m1==wmma[0]");
        try expectF32BitsEq(sf8, sw65[0 .. 8 * dim], "hc_up_mix f32==wmma[0..8]");
    }
    std.debug.print("PASS [4/8] ALL 16 HC up-mix kernels (q8 m1/m4/f32 + WMMA i8 x HINT4..8, M=1..65, 0-ULP cross-match)!\n", .{});
}

/// [5/8] ALL 24 W8A8 MoE decode/verify kernels (`gu_k64`, `dn_w1`, `gu_dedup_k32`, `dn_dedup_k32` x HINT2..8).
fn testMoeDecQ8All(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = try validateHintTicket(bump.cap);
    const widths = [_]u8{ 2, 3, 4, 5, 6, 8 };

    // 5a. gu_q8_k64 (K=1024 to exercise all 4 K-stripes) + dn_q8_w1 (K=512) at M=1 and M=8 with -0 & NaN
    {
        const E: usize = 8;
        const top_k: usize = 8;
        const N: usize = 67;
        for (widths) |bits| {
            // GU k64 (K=1024)
            {
                const K: usize = 1024;
                const n_blk = K / 256;
                const pw = try buildRandomPackedWeight(alloc, bits, E * N, K, 0xB100 + @as(u64, bits));
                defer pw.deinit(alloc);
                var prng = std.Random.DefaultPrng.init(0xB200 + @as(u64, bits));
                const ws = try alloc.alloc(f32, E * N * n_blk);
                defer alloc.free(ws);
                for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

                var nb: [64]u8 = undefined;
                const gun = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_moe_gu_q8_b{d}_k64", .{bits}, 0);
                var p_gu = try ctx.dev.compileKernel(.hsaco, hsaco, gun, .fast);
                defer p_gu.deinit();

                for ([_]usize{ 1, 8 }) |M| {
                    const xq = try alloc.alloc(i8, M * K);
                    defer alloc.free(xq);
                    const xs = try alloc.alloc(f32, M * n_blk);
                    defer alloc.free(xs);
                    for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                    for (xs, 0..) |*v, idx| v.* = (prng.random().float(f32) - 0.5) * 0.04 * (if (idx % 2 == 1) @as(f32, 4096.0) else 1.0);
                    if (M == 8) {
                        @memset(xq[1 * K ..][0..K], 0);
                        xs[2 * n_blk + 1] = std.math.nan(f32);
                    }
                    const topk_ids = try alloc.alloc(u32, M * top_k);
                    defer alloc.free(topk_ids);
                    for (0..M * top_k) |i| topk_ids[i] = @intCast((i * 3 + 1) % E);

                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs));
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
                    try enc.launchThreadgroups(ticket, .{ @intCast(M * top_k * N), 1, 1 }, .{ 64, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const want = try alloc.alloc(f32, M * top_k * N);
                    defer alloc.free(want);
                    for (0..M) |m| for (0..top_k) |s| {
                        const e = topk_ids[m * top_k + s];
                        for (0..N) |n| {
                            const r = @as(usize, e) * N + n;
                            want[(m * top_k + s) * N + n] = k64RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[r * K ..][0..K], ws[r * n_blk ..][0..n_blk], K);
                        }
                    };
                    const got_b = try alloc.alignedAlloc(u8, .of(f32), M * top_k * N * 4 + GUARD_BYTES);
                    defer alloc.free(got_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                    try checkGuard(got_b, M * top_k * N * 4, gun);
                    try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. M * top_k * N * 4]), want, gun);
                }
            }

            // DN w1 (K=512)
            {
                const K: usize = 512;
                const n_blk = K / 256;
                const pw = try buildRandomPackedWeight(alloc, bits, E * N, K, 0xB300 + @as(u64, bits));
                defer pw.deinit(alloc);
                var prng = std.Random.DefaultPrng.init(0xB400 + @as(u64, bits));
                const ws = try alloc.alloc(f32, E * N * n_blk);
                defer alloc.free(ws);
                for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

                var nb: [64]u8 = undefined;
                const dnn = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_moe_dn_q8_b{d}_w1", .{bits}, 0);
                var p_dn = try ctx.dev.compileKernel(.hsaco, hsaco, dnn, .fast);
                defer p_dn.deinit();

                for ([_]usize{ 1, 8 }) |M| {
                    const xq = try alloc.alloc(i8, M * top_k * K);
                    defer alloc.free(xq);
                    const xs = try alloc.alloc(f32, M * top_k * n_blk);
                    defer alloc.free(xs);
                    for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                    for (xs, 0..) |*v, idx| v.* = (prng.random().float(f32) - 0.5) * 0.04 * (if (idx % 2 == 1) @as(f32, 4096.0) else 1.0);
                    if (M == 8) {
                        @memset(xq[1 * top_k * K ..][0 .. top_k * K], 0);
                        xs[2 * top_k * n_blk + 1] = std.math.nan(f32);
                    }
                    const topk_ids = try alloc.alloc(u32, M * top_k);
                    defer alloc.free(topk_ids);
                    const topk_w = try alloc.alloc(f32, M * top_k);
                    defer alloc.free(topk_w);
                    for (0..M * top_k) |i| {
                        topk_ids[i] = @intCast((i * 3 + 1) % E);
                        topk_w[i] = 0.05 + 0.02 * @as(f32, @floatFromInt(i % 8));
                    }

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
    }

    // 5b. Deduplicated MoE GU k32 (K=1024) + DN k32 (K=512): ALL 4 tokens vs exact CPU ref + M=1==M=4[0] 0-ULP!
    {
        const E: usize = 12;
        const top_k: usize = 8;
        const N: usize = 67;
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

        for (widths) |bits| {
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

                // Run M=1 on token 0 -> 0-ULP match with row 0 of M=4!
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
                        if (@as(u32, @bitCast(got4[(m * top_k + s) * N + n])) != @as(u32, @bitCast(even_acc + odd_acc))) return error.ParityMismatch;
                    }
                };
            }

            // DN dedup k32 (K=512): ALL 4 tokens verified against exact ascending-exp_id CPU ref + M=1==M=4[0] 0-ULP!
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

                // Exact CPU reference across ALL 4 tokens in ascending unique-expert order (0-ULP!)
                const want4 = try alloc.alloc(f32, 4 * N);
                defer alloc.free(want4);
                for (0..4) |m| for (0..N) |n| {
                    var comb: f32 = 0.0;
                    for (0..ucnt4[0]) |u| {
                        if ((umask4[u] & (@as(u32, 1) << @intCast(m))) == 0) continue;
                        const s = (uslots4[u] >> @intCast(m * 4)) & 0xF;
                        const slot = m * top_k + s;
                        const r = @as(usize, uid4[u]) * N + n;
                        const y_e = wmmaI8RowCpuRef(xq[slot * K ..][0..K], xs[slot * n_blk ..][0..n_blk], pw.decoded_i8[r * K ..][0..K], ws[r * n_blk ..][0..n_blk], K);
                        comb = @mulAdd(f32, y_e, topk_w[slot], comb);
                    }
                    want4[m * N + n] = comb;
                };
                try expectF32BitsEq(got4, want4, dnn);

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

    std.debug.print("PASS [5/8] ALL 24 W8A8 MoE decode/dedup kernels (gu_k64, dn_w1, gu/dn_dedup_k32 x HINT2..8) 0-ULP!\n", .{});
}

/// [6/8] ALL 9 dense WMMA kernels + ALL 38 MoE WMMA/group/tiles kernels (`moe_group_any` full 4-buffer check + overflow guard).
fn testWmmaAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = try validateHintTicket(bump.cap);

    // 6a. Dense WMMA (9 kernels: 64x64, 128x128 x HINT4..8 + b4_m128_k256)
    {
        const widths = [_]u8{ 4, 5, 6, 8 };
        const test_ms = [_]usize{ 1, 3, 8, 9, 15, 16, 17, 33, 64, 65, 127, 128, 129, 512, 513 };
        const N: usize = 137;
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
            for (0..max_m) |m| {
                for (0..K) |k| xq[m * K + k] = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                for (0..n_blk) |g| xs[m * n_blk + g] = (prng.random().float(f32) - 0.5) * 0.04 * (if (g % 2 == 1) @as(f32, 4096.0) else 1.0);
            }
            xs[nan_row * n_blk + 1] = std.math.nan(f32);
            @memset(xq[zero_row * K ..][0..K], 0);

            const ws_row_tmp = try alloc.alloc(f32, n_blk);
            defer alloc.free(ws_row_tmp);
            const want = try alloc.alloc(f32, max_m * N);
            defer alloc.free(want);
            for (0..N) |n| {
                for (0..n_blk) |g| ws_row_tmp[g] = ws[g * N + n];
                for (0..max_m) |m| want[m * N + n] = wmmaI8RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[n * K ..][0..K], ws_row_tmp, K);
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
                    const params: QsRdnaHintWmmaParams = .{ .M = @intCast(M), .N = N, .K = K, .y_stride = N, .y_col_off = 0 };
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
            }
        }
        std.debug.print("  PASS Dense WMMA (9 kernels: HINT4..8 x 64/128/m128_k256, 15 M values, signed A&B, NaN/-0) 0-ULP!\n", .{});
    }

    // 6b. qs_rdna_hint_moe_group_any: verify ALL 4 output buffers (einfo, slot_tok, slot_w, tok_slot) + ALL 4 guards!
    {
        var p_grp = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_group_any", .fast);
        defer p_grp.deinit();
        const C: usize = 517;
        const top_k: usize = 8;
        const E: usize = 256;
        const total = C * top_k;
        const ids = try alloc.alloc(u32, total);
        defer alloc.free(ids);
        const wts = try alloc.alloc(f32, total);
        defer alloc.free(wts);
        for (0..total) |i| {
            ids[i] = @intCast((i * 17 + 5) % E);
            wts[i] = @as(f32, @floatFromInt((i % 13) + 1)) * 0.05;
        }
        bump.reset();
        const d_ids = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ids));
        const d_wts = try bump.upload(ctx.queue, std.mem.sliceAsBytes(wts));
        const d_ei = try bump.allocGuarded(ctx.queue, alloc, E * 8);
        const d_st = try bump.allocGuarded(ctx.queue, alloc, total * 4);
        const d_sw = try bump.allocGuarded(ctx.queue, alloc, total * 4);
        const d_ts = try bump.allocGuarded(ctx.queue, alloc, total * 4);
        const gp: QsRdnaHintMoeGroupAnyParams = .{ .C = C, .K = top_k, .E = E };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_grp);
        try enc.setBuffer(bump.arena.buf.raw, d_ids, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_wts, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_ei, 2);
        try enc.setBuffer(bump.arena.buf.raw, d_st, 3);
        try enc.setBuffer(bump.arena.buf.raw, d_sw, 4);
        try enc.setBuffer(bump.arena.buf.raw, d_ts, 5);
        try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintMoeGroupAnyParams), 6);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const ei_b = try alloc.alignedAlloc(u8, .of(u32), E * 8 + GUARD_BYTES);
        defer alloc.free(ei_b);
        const st_b = try alloc.alignedAlloc(u8, .of(u32), total * 4 + GUARD_BYTES);
        defer alloc.free(st_b);
        const sw_b = try alloc.alignedAlloc(u8, .of(f32), total * 4 + GUARD_BYTES);
        defer alloc.free(sw_b);
        const ts_b = try alloc.alignedAlloc(u8, .of(u32), total * 4 + GUARD_BYTES);
        defer alloc.free(ts_b);
        try bump.arena.buf.copyToHost(ctx.queue, ei_b, d_ei);
        try bump.arena.buf.copyToHost(ctx.queue, st_b, d_st);
        try bump.arena.buf.copyToHost(ctx.queue, sw_b, d_sw);
        try bump.arena.buf.copyToHost(ctx.queue, ts_b, d_ts);
        try checkGuard(ei_b, E * 8, "moe_group_any einfo");
        try checkGuard(st_b, total * 4, "moe_group_any slot_tok");
        try checkGuard(sw_b, total * 4, "moe_group_any slot_w");
        try checkGuard(ts_b, total * 4, "moe_group_any tok_slot");

        // Exact CPU reference for all 4 arrays (strictly ascending idx per expert)!
        var want_ei: [E * 2]u32 = @splat(0);
        for (ids) |e| want_ei[e * 2 + 1] += 1;
        var cur_off: u32 = 0;
        var cursors: [E]u32 = undefined;
        for (0..E) |e| {
            want_ei[e * 2 + 0] = cur_off;
            cursors[e] = cur_off;
            cur_off += want_ei[e * 2 + 1];
        }
        const want_st = try alloc.alloc(u32, total);
        defer alloc.free(want_st);
        const want_sw = try alloc.alloc(f32, total);
        defer alloc.free(want_sw);
        const want_ts = try alloc.alloc(u32, total);
        defer alloc.free(want_ts);
        for (0..total) |idx| {
            const e = ids[idx];
            const slot = cursors[e];
            cursors[e] += 1;
            want_ts[idx] = slot;
            want_st[slot] = @intCast(idx / top_k);
            want_sw[slot] = wts[idx];
        }
        if (!std.mem.eql(u32, std.mem.bytesAsSlice(u32, ei_b[0 .. E * 8]), &want_ei)) return error.ParityMismatch;
        if (!std.mem.eql(u32, std.mem.bytesAsSlice(u32, st_b[0 .. total * 4]), want_st)) return error.ParityMismatch;
        if (!std.mem.eql(u32, std.mem.bytesAsSlice(u32, ts_b[0 .. total * 4]), want_ts)) return error.ParityMismatch;
        try expectF32BitsEq(std.mem.bytesAsSlice(f32, sw_b[0 .. total * 4]), want_sw, "moe_group_any slot_w");
    }

    // 6c. MoE WMMA (36 kernels: GU/DN x HINT2..8 x k256/t32_k256/t64_n128_k128) + moe_tiles exact + overflow guard
    {
        const widths = [_]u8{ 2, 3, 4, 5, 6, 8 };
        const E: usize = 8;
        const N: usize = 137;
        const K: usize = 1024;
        const n_blk = K / 256;
        const cnts = [E]u32{ 1, 0, 3, 33, 7, 15, 16, 80 };
        const n_slots: usize = 1 + 3 + 33 + 7 + 15 + 16 + 80;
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

        // Fail-closed overflow guard on moe_tiles
        {
            var ei_ov: [512]u32 = @splat(0);
            for (0..10) |e| {
                ei_ov[e * 2 + 0] = @intCast(e * 16);
                ei_ov[e * 2 + 1] = 16;
            }
            bump.reset();
            const d_ei = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ei_ov));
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
            for (xs, 0..) |*v, i| v.* = (prng.random().float(f32) - 0.5) * 0.04 * (if (i % 2 == 1) @as(f32, 4096.0) else 1.0);
            xs[2 * n_blk + 1] = std.math.nan(f32);
            @memset(xq[4 * K ..][0..K], 0);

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
        }
        std.debug.print("  PASS MoE WMMA + group/tiles (38 kernels: HINT2..8 x k256/t32_k256/t64_n128_k128, NaN/-0/guards) 0-ULP!\n", .{});
    }
    std.debug.print("PASS [6/8] ALL 47 WMMA dense + grouped MoE + group_any + moe_tiles kernels 0-ULP!\n", .{});
}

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

/// [7/8] Real GPU-level mutant checks across ALL 8 kernel families (unpack, rot/quant, dense GEMV Q8,
///       HC up-mix, dense WMMA, MoE dec Q8, MoE WMMA, HF GDN): flipping 1 GPU input byte/bit MUST be caught!
fn testGpuMutants(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = try validateHintTicket(bump.cap);

    // Mutant 1 (unpack): corrupt 1 packed code byte on GPU -> SHA-256 / byte check catches it
    {
        var pso = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_v2_unpack_b4_i8", .fast);
        defer pso.deinit();
        const spec = hint_v2.specForBits(4).?;
        var raw_c: [256]u8 = undefined;
        for (0..256) |i| raw_c[i] = @intCast(i % 16);
        var packed_c: [128]u8 = undefined;
        hint_v2.packBlock256Codes(spec, &raw_c, &packed_c);
        var ms: [16]u8 = @splat(5);
        var want: [256]i8 = undefined;
        hint_v2.decodeBlock256ToI8(spec, &packed_c, &ms, &want);
        packed_c[7] ^= 0x0F; // real GPU input mutation
        bump.reset();
        const d_c = try bump.upload(ctx.queue, &packed_c);
        const d_m = try bump.upload(ctx.queue, &ms);
        const d_o = try bump.alloc(256);
        const up: hint_v2.HintV2UnpackParams = .{ .num_blocks = 1 };
        const geo = kg_fmt.launchGeometryHintV2Unpack(1);
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, pso);
        try enc.setBuffer(bump.arena.buf.raw, d_c, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_m, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_o, 2);
        try enc.setBytes(@ptrCast(&up), @sizeOf(@TypeOf(up)), 3);
        try enc.launchThreadgroups(ticket, .{ geo.grid_x, 1, 1 }, .{ geo.tg_x, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        var got_u8: [256]u8 = undefined;
        try bump.arena.buf.copyToHost(ctx.queue, &got_u8, d_o);
        if (std.mem.eql(i8, @ptrCast(&got_u8), &want)) return error.MutantNotCaught;
    }

    // Mutant 2 (rot/quant): corrupt 1 f32 element in FWHT input -> GPU output diverges from clean ref
    {
        var pso = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_fwht256_quant_i8_w4", .fast);
        defer pso.deinit();
        var x: [256]f32 = undefined;
        for (0..256) |i| x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 128)) * 0.02;
        var want_q: [256]i8 = undefined;
        const want_s = fwht256QuantCpuRef(&x, 0, &want_q);
        x[42] += 1.5; // real GPU input mutation
        bump.reset();
        const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&x));
        const d_q = try bump.alloc(256);
        const d_s = try bump.alloc(4);
        const rp: QsHintRotParams = .{ .M = 1, .K = 256, .x_row_stride = 256, .y_row_stride = 256 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, pso);
        try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_q, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_s, 2);
        try enc.setBytes(@ptrCast(&rp), @sizeOf(QsHintRotParams), 3);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        var got_q_u8: [256]u8 = undefined;
        var got_s = [1]f32{0.0};
        try bump.arena.buf.copyToHost(ctx.queue, &got_q_u8, d_q);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(&got_s), d_s);
        const got_q: []const i8 = @ptrCast(&got_q_u8);
        if (@as(u32, @bitCast(got_s[0])) == @as(u32, @bitCast(want_s)) and std.mem.eql(i8, got_q, &want_q)) {
            std.debug.print("FAIL Mutant 2 (fwht256_quant_i8_w4) not caught\n", .{});
            return error.MutantNotCaught;
        }
    }

    // Mutant 3 & 4 (dense GEMV Q8 + dense WMMA): corrupt 1 weight scale bit -> BOTH GPU kernels diverge
    {
        const N: usize = 64;
        const K: usize = 256;
        const pw = try buildRandomPackedWeight(alloc, 4, N, K, 0xF101);
        defer pw.deinit(alloc);
        var ws: [N]f32 = undefined;
        for (0..N) |i| ws[i] = 0.03 + 0.001 * @as(f32, @floatFromInt(i));
        var xq: [K]i8 = undefined;
        for (0..K) |i| xq[i] = @intCast(@as(i32, @intCast(i % 100)) - 50);
        var xs = [1]f32{0.025};
        var want: [N]f32 = undefined;
        for (0..N) |n| want[n] = wmmaI8RowCpuRef(&xq, &xs, pw.decoded_i8[n * K ..][0..K], ws[n .. n + 1], K);

        // Mutate ws[17] by flipping sign / exponent bit
        ws[17] = -ws[17];
        var p_g = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_gemv_q8_b4_m1", .fast);
        defer p_g.deinit();
        var p_w = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_gemm_wmma_b4_i8", .fast);
        defer p_w.deinit();

        bump.reset();
        const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&xq));
        const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&xs));
        const d_wq = try bump.upload(ctx.queue, pw.codes);
        const d_wm = try bump.upload(ctx.queue, pw.mscales);
        const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ws));
        const d_yg = try bump.alloc(N * 4);
        const d_yw = try bump.alloc(N * 4);
        const gp: QsRdnaHintGemvParams = .{ .M = 1, .N = N, .K = K, .x_stride = K, .y_stride = N, .y_col_off = 0 };
        const wp: QsRdnaHintWmmaParams = .{ .M = 1, .N = N, .K = K, .y_stride = N, .y_col_off = 0 };
        var cb = try ctx.beginCommandBuffer(true);
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_g);
            try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_yg, 5);
            try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintGemvParams), 6);
            try enc.launchThreadgroups(ticket, .{ N / 2, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_w);
            try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_yw, 5);
            try enc.setBytes(@ptrCast(&wp), @sizeOf(QsRdnaHintWmmaParams), 6);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();
        var got_g: [N]f32 = undefined;
        var got_w: [N]f32 = undefined;
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(&got_g), d_yg);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(&got_w), d_yw);
        if (@as(u32, @bitCast(got_g[17])) == @as(u32, @bitCast(want[17]))) return error.MutantNotCaught;
        if (@as(u32, @bitCast(got_w[17])) == @as(u32, @bitCast(want[17]))) return error.MutantNotCaught;
    }

    // Mutant 5 (HC up-mix): flip 1 stream's xn value -> GPU hc_up_mix_b4_i8 diverges from clean ref
    {
        const dim: usize = 64;
        const pw = try buildRandomPackedWeight(alloc, 4, 4 * dim, 256, 0xF102);
        defer pw.deinit(alloc);
        var ws: [4 * dim]f32 = @splat(0.02);
        var xn: [4 * dim]f32 = undefined;
        for (0..4 * dim) |i| xn[i] = 0.5 + 0.01 * @as(f32, @floatFromInt(i % 17));
        var xq: [256]i8 = @splat(11);
        var xs = [1]f32{0.03};
        const clean = hcUpMixCpuRef(&xq, xs[0], pw.decoded_i8, &ws, &xn, dim, 9);
        xn[2 * dim + 9] += 100.0; // real GPU input mutation
        var p_hc = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_hc_up_mix_b4_i8", .fast);
        defer p_hc.deinit();
        bump.reset();
        const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&xq));
        const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&xs));
        const d_wq = try bump.upload(ctx.queue, pw.codes);
        const d_wm = try bump.upload(ctx.queue, pw.mscales);
        const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ws));
        const d_xn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&xn));
        const d_y = try bump.alloc(dim * 4);
        const hp: QsRdnaHintHcUpMixParams = .{ .M = 1, .dim = dim };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_hc);
        try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
        try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
        try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
        try enc.setBuffer(bump.arena.buf.raw, d_xn, 5);
        try enc.setBuffer(bump.arena.buf.raw, d_y, 6);
        try enc.setBytes(@ptrCast(&hp), @sizeOf(QsRdnaHintHcUpMixParams), 7);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 128, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        var got: [dim]f32 = undefined;
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(&got), d_y);
        if (@abs(got[9] - clean) < 0.01) {
            std.debug.print("FAIL Mutant 5 (hc_up_mix) not caught: got={d} clean={d}\n", .{ got[9], clean });
            return error.MutantNotCaught;
        }
    }

    // Mutant 6 & 7 (MoE dec Q8 + MoE WMMA): swap expert ID `0 -> 1` -> GPU MoE kernels diverge
    {
        const E: usize = 2;
        const N: usize = 64;
        const K: usize = 256;
        const pw = try buildRandomPackedWeight(alloc, 4, E * N, K, 0xF103);
        defer pw.deinit(alloc);
        var ws: [E * N]f32 = undefined;
        for (0..E * N) |i| ws[i] = 0.02 + 0.0005 * @as(f32, @floatFromInt(i));
        var xq: [K]i8 = undefined;
        for (0..K) |i| xq[i] = @intCast(@as(i32, @intCast(i % 90)) - 45);
        var xs = [1]f32{0.03};
        const want_e0 = wmmaI8RowCpuRef(&xq, &xs, pw.decoded_i8[0..K], ws[0..1], K);

        // Pass expert 1 instead of 0 to both moe_gu_q8_b4_k64 and moe_gu_wmma_b4_i8_k256
        var bad_id = [1]u32{1};
        var t_cnt = [1]u32{1};
        var tiles = [4]u32{ 1, 0, 1, 0 }; // exp_id=1, row0=0, R=1
        var slot_tok = [1]u32{0};
        var p_md = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_gu_q8_b4_k64", .fast);
        defer p_md.deinit();
        var p_mw = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_gu_wmma_b4_i8_k256", .fast);
        defer p_mw.deinit();
        bump.reset();
        const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&xq));
        const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&xs));
        const d_id = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&bad_id));
        const d_wq = try bump.upload(ctx.queue, pw.codes);
        const d_wm = try bump.upload(ctx.queue, pw.mscales);
        const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ws));
        const d_tc = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&t_cnt));
        const d_tl = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&tiles));
        const d_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&slot_tok));
        const d_yd = try bump.alloc(N * 4);
        const d_yw = try bump.alloc(N * 4);
        const dp: QsRdnaHintMoeDecParams = .{ .M = 1, .N = N, .K = K, .top_k = 1, .x_stride = K, .y_stride = N };
        const wp: QsRdnaHintMoeWmmaParams = .{ .N = N, .K = K, .max_tiles = 1 };
        var cb = try ctx.beginCommandBuffer(true);
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_md);
            try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_id, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_wq, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_wm, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_ws, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_yd, 6);
            try enc.setBytes(@ptrCast(&dp), @sizeOf(QsRdnaHintMoeDecParams), 7);
            try enc.launchThreadgroups(ticket, .{ N, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_mw);
            try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_tc, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_tl, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_st, 7);
            try enc.setBuffer(bump.arena.buf.raw, d_yw, 8);
            try enc.setBytes(@ptrCast(&wp), @sizeOf(QsRdnaHintMoeWmmaParams), 9);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();
        var got_d: [N]f32 = undefined;
        var got_w: [N]f32 = undefined;
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(&got_d), d_yd);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(&got_w), d_yw);
        if (@as(u32, @bitCast(got_d[0])) == @as(u32, @bitCast(want_e0))) return error.MutantNotCaught;
        if (@as(u32, @bitCast(got_w[0])) == @as(u32, @bitCast(want_e0))) return error.MutantNotCaught;
    }

    std.debug.print("PASS [7/8] GPU kernel-level mutants caught across unpack, rot/quant, GEMV Q8, WMMA, HC up-mix, MoE dec & MoE WMMA!\n", .{});
}

/// [8/8] HF head-order (`hk = hv >> 1`) GDN recurrence parity (P5):
///   - Missing kernel MUST fail (never skip!).
///   - `4x k_delta128_cb_hf` == `1x k_delta128_b4_fast_hf` **bit-for-bit (0-ULP)** on ALL 4 tokens' outputs AND all 4 checkpoints!
///   - GPU `pf_gdn_scan_hf` & `k_delta128_cb_hf` verified against `quickgroup_rdna_recurrent` CPU references with `.hf_div2`.
///   - Mutant check: `.gguf_mod16` head-order CPU ref MUST diverge from GPU `.hf_div2` output!
fn testHfGdnParity(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    var p_scan = try ctx.dev.compileKernel(.hsaco, hsaco, "pf_gdn_scan_hf", .fast);
    defer p_scan.deinit();
    var p_cb = try ctx.dev.compileKernel(.hsaco, hsaco, "k_delta128_cb_hf", .fast);
    defer p_cb.deinit();
    var p_b4 = try ctx.dev.compileKernel(.hsaco, hsaco, "k_delta128_b4_fast_hf", .fast);
    defer p_b4.deinit();

    const ticket = try validateHintTicket(bump.cap);
    const n_tok: u32 = 5;
    const qkv_rows: usize = 16;
    const state_elems: usize = kg_rec.STATE_ELEMS;
    var prng = std.Random.DefaultPrng.init(0xD100);
    const qkv_init = try alloc.alloc(f32, qkv_rows * kg_rec.QKV_ROW_ELEMS);
    defer alloc.free(qkv_init);
    for (qkv_init) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
    const ba = try alloc.alloc(f32, n_tok * kg_rec.BA_ROW_ELEMS);
    defer alloc.free(ba);
    for (ba) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.4;
    const dt_bias = try alloc.alloc(f32, kg_rec.V_HEADS);
    defer alloc.free(dt_bias);
    const ssm_a = try alloc.alloc(f32, kg_rec.V_HEADS);
    defer alloc.free(ssm_a);
    const ssm_norm = try alloc.alloc(f32, kg_rec.HEAD_DIM);
    defer alloc.free(ssm_norm);
    for (0..kg_rec.V_HEADS) |h| {
        dt_bias[h] = -0.2 + 0.01 * @as(f32, @floatFromInt(h));
        ssm_a[h] = -0.5 - 0.02 * @as(f32, @floatFromInt(h));
    }
    for (ssm_norm) |*v| v.* = 1.0;

    // 1. CPU reference for pf_gdn_scan_hf(5) with .hf_div2 AND mutant .gguf_mod16!
    const ref_scan_qkv = try alloc.dupe(f32, qkv_init);
    defer alloc.free(ref_scan_qkv);
    const ref_scan_st = try alloc.alloc(f32, state_elems);
    defer alloc.free(ref_scan_st);
    @memset(ref_scan_st, 0.0);
    try kg_rec.pfGdnScanRefWithHeadOrder(ref_scan_qkv, ba, ref_scan_st, dt_bias, ssm_a, n_tok, kg_rec.UnaryOracle.IEEE_FALLBACK, .hf_div2);

    const mut_gguf_qkv = try alloc.dupe(f32, qkv_init);
    defer alloc.free(mut_gguf_qkv);
    const mut_gguf_st = try alloc.alloc(f32, state_elems);
    defer alloc.free(mut_gguf_st);
    @memset(mut_gguf_st, 0.0);
    try kg_rec.pfGdnScanRefWithHeadOrder(mut_gguf_qkv, ba, mut_gguf_st, dt_bias, ssm_a, n_tok, kg_rec.UnaryOracle.IEEE_FALLBACK, .gguf_mod16);

    // Run A: GPU pf_gdn_scan_hf(5)
    const st_a = try alloc.alloc(f32, state_elems);
    defer alloc.free(st_a);
    const qkv_a = try alloc.alloc(f32, n_tok * kg_rec.QKV_ROW_ELEMS);
    defer alloc.free(qkv_a);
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
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(qkv_a), d_qkv);
    }

    // Verify GPU pf_gdn_scan_hf(5) vs CPU .hf_div2 reference (tight tol for hw rsq/exp/log vs IEEE_FALLBACK)
    try expectF32CloseOrNan(st_a, ref_scan_st, 1e-5, 1e-4, "pf_gdn_scan_hf state vs .hf_div2 ref");
    for (0..n_tok) |t| {
        const off = t * kg_rec.QKV_ROW_ELEMS + 4096;
        try expectF32CloseOrNan(qkv_a[off .. off + 4096], ref_scan_qkv[off .. off + 4096], 1e-5, 1e-4, "pf_gdn_scan_hf out vs .hf_div2 ref");
    }
    // Verify mutant .gguf_mod16 diverges sharply from GPU .hf_div2 output!
    var max_gguf_diff: f32 = 0.0;
    for (st_a, mut_gguf_st) |a, m| max_gguf_diff = @max(max_gguf_diff, @abs(a - m));
    if (max_gguf_diff < 1e-2) {
        std.debug.print("FAIL HF GDN mutant: .gguf_mod16 did not diverge from .hf_div2 (max={e})\n", .{max_gguf_diff});
        return error.MutantNotCaught;
    }

    // Run B: GPU pf_gdn_scan_hf(1) + 4x k_delta128_cb_hf (capturing ALL 4 outputs & ALL 4 checkpoint states!)
    var cb_outs: [4][]f32 = undefined;
    var cb_cks: [4][]f32 = undefined;
    for (0..4) |ti| {
        cb_outs[ti] = try alloc.alloc(f32, 4096);
        cb_cks[ti] = try alloc.alloc(f32, state_elems);
    }
    defer for (0..4) |ti| {
        alloc.free(cb_outs[ti]);
        alloc.free(cb_cks[ti]);
    };
    const st_after_1 = try alloc.alloc(f32, state_elems);
    defer alloc.free(st_after_1);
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
        const one: u32 = 1;
        {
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
            try enc.setBytes(@ptrCast(&one), 4, 8);
            try enc.launchThreadgroups(ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(st_after_1), d_st);
        }
        for (0..4) |ti| {
            const tok_i = ti + 1;
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_cb);
            try enc.setBuffer(bump.arena.buf.raw, d_q8, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_qkv + tok_i * kg_rec.QKV_ROW_ELEMS * 4, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_z + tok_i * 4096 * 4, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_ba + tok_i * kg_rec.BA_ROW_ELEMS * 4, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
            for (0..4) |si| try enc.setBuffer(bump.arena.buf.raw, d_st, @intCast(8 + si));
            try enc.launchThreadgroups(ticket, .{ 256, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(cb_outs[ti]), d_qkv + (tok_i * kg_rec.QKV_ROW_ELEMS + 4096) * 4);
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(cb_cks[ti]), d_st);
        }
    }

    // Verify 4x k_delta128_cb_hf vs CPU delta128CbRefWithHeadOrder(..., .hf_div2)
    {
        const cpu_st = try alloc.dupe(f32, st_after_1);
        defer alloc.free(cpu_st);
        const cpu_qkv = try alloc.dupe(f32, qkv_init);
        defer alloc.free(cpu_qkv);
        var slots = [1][]f32{cpu_st};
        for (0..4) |ti| {
            const tok_i = ti + 1;
            const row = cpu_qkv[tok_i * kg_rec.QKV_ROW_ELEMS ..][0..kg_rec.QKV_ROW_ELEMS];
            try kg_rec.delta128CbRefWithHeadOrder(
                row,
                ba[tok_i * kg_rec.BA_ROW_ELEMS ..][0..kg_rec.BA_ROW_ELEMS],
                &slots,
                dt_bias,
                ssm_a,
                kg_rec.UnaryOracle.IEEE_FALLBACK,
                .hf_div2,
            );
            try expectF32CloseOrNan(cb_outs[ti], row[4096 .. 4096 + 4096], 1e-5, 1e-4, "k_delta128_cb_hf out vs .hf_div2 ref");
            try expectF32CloseOrNan(cb_cks[ti], cpu_st, 1e-5, 1e-4, "k_delta128_cb_hf state vs .hf_div2 ref");
        }
    }

    // Run C: GPU pf_gdn_scan_hf(1) + 1x k_delta128_b4_fast_hf(4) -> 0-ULP bit-for-bit match with 4x k_delta128_cb_hf!
    var b4_outs: [4][]f32 = undefined;
    var b4_cks: [4][]f32 = undefined;
    for (0..4) |ti| {
        b4_outs[ti] = try alloc.alloc(f32, 4096);
        b4_cks[ti] = try alloc.alloc(f32, state_elems);
    }
    defer for (0..4) |ti| {
        alloc.free(b4_outs[ti]);
        alloc.free(b4_cks[ti]);
    };
    {
        bump.reset();
        const d_q8 = try bump.alloc(64 * 1024);
        const d_qkv = try bump.upload(ctx.queue, std.mem.sliceAsBytes(qkv_init));
        const d_z = try bump.alloc(n_tok * 4096 * 4);
        const d_ba = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ba));
        const d_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(st_after_1));
        const d_cks = [4]usize{
            try bump.alloc(state_elems * 4),
            try bump.alloc(state_elems * 4),
            try bump.alloc(state_elems * 4),
            try bump.alloc(state_elems * 4),
        };
        const d_dt = try bump.upload(ctx.queue, std.mem.sliceAsBytes(dt_bias));
        const d_sa = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_a));
        const d_sn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_norm));
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_b4);
        try enc.setBuffer(bump.arena.buf.raw, d_q8, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_qkv + 1 * kg_rec.QKV_ROW_ELEMS * 4, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_z + 1 * 4096 * 4, 2);
        try enc.setBuffer(bump.arena.buf.raw, d_ba + 1 * kg_rec.BA_ROW_ELEMS * 4, 3);
        try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
        try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
        try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
        try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
        for (0..4) |ti| try enc.setBuffer(bump.arena.buf.raw, d_cks[ti], @intCast(8 + ti));
        try enc.launchThreadgroups(ticket, .{ 256, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        for (0..4) |ti| {
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(b4_outs[ti]), d_qkv + ((ti + 1) * kg_rec.QKV_ROW_ELEMS + 4096) * 4);
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(b4_cks[ti]), d_cks[ti]);
        }
    }

    for (0..4) |ti| {
        try expectF32BitsEq(b4_outs[ti], cb_outs[ti], "4x cb_hf == b4_fast_hf out (0-ULP)");
        try expectF32BitsEq(b4_cks[ti], cb_cks[ti], "4x cb_hf == b4_fast_hf ckpt state (0-ULP)");
    }

    std.debug.print("PASS [8/8] HF GDN parity: 4x k_delta128_cb_hf == k_delta128_b4_fast_hf 0-ULP (4 outs + 4 ckpts), CPU .hf_div2 ref match, .gguf_mod16 mutant caught (diff={e})!\n", .{max_gguf_diff});
}

fn nowNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1_000_000_000 + @as(i64, ts.nsec);
}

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

fn runSpeedGate(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump, max_m: usize) !void {
    std.debug.print("\n=== SPEED GATE: Dense [12288, 2048] (GDN QKVZ) W8A8 GEMV vs Inline-WMMA (all tile shapes) ===\n", .{});
    const N: usize = 12288;
    const K: usize = 2048;
    const n_blk = K / 256;
    const ms_all = [_]usize{ 1, 2, 4, 8, 9, 12, 16, 17, 64, 128, 256, 384, 512, 1024, 2048 };
    const widths = [_]u8{ 4, 5, 6, 8 };

    for (widths) |bits| {
        var gemv_nb: [64]u8 = undefined;
        const gemv_name = try std.fmt.bufPrintSentinel(&gemv_nb, "qs_rdna_hint_gemv_q8_b{d}_f32", .{bits}, 0);
        var p_gemv = try ctx.dev.compileKernel(.hsaco, hsaco, gemv_name, .fast);
        defer p_gemv.deinit();

        bump.reset();
        const c_bytes: usize = N * n_blk * (if (bits == 8) @as(usize, 256) else @as(usize, bits) * 32);
        const m_bytes: usize = if (bits == 8) 64 else N * n_blk * (if (bits == 2) @as(usize, 20) else 16);
        const d_x_q = try bump.alloc(max_m * K);
        const d_x_s = try bump.alloc(max_m * n_blk * 4);
        const d_wq = try bump.alloc(c_bytes);
        const d_wm = try bump.alloc(m_bytes);
        const d_ws = try bump.alloc(n_blk * N * 4);
        const d_y = try bump.alloc(max_m * N * 4);

        const ticket = try validateHintTicket(bump.cap);
        std.debug.print("  HINT{d} [N={d}, K={d}]:\n", .{ bits, N, K });
        for (ms_all) |M| {
            if (M > max_m) continue;
            var gemv_us: f64 = -1.0;
            if (M <= 16) {
                const gp: QsRdnaHintGemvParams = .{ .M = @intCast(M), .N = N, .K = K, .x_stride = K, .y_stride = N, .y_col_off = 0 };
                gemv_us = try timeLaunch(ctx, bump, ticket, p_gemv, &.{ d_x_q, d_x_s, d_wq, d_wm, d_ws, d_y }, gp, N / 8, 128);
            }
            const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
            const wp: QsRdnaHintWmmaParams = .{ .M = @intCast(M), .N = N, .K = K, .y_stride = N, .y_col_off = 0 };
            std.debug.print("    M={d:4}: gemv_q8={d:7.1}us\n", .{ M, gemv_us });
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

const MOE_GATE_EXPERTS: usize = 256;
const MOE_GATE_N: usize = 1024;

fn runMoeSpeedGate(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump, max_m: usize) !void {
    const E = MOE_GATE_EXPERTS;
    const N = MOE_GATE_N;
    const K: usize = 2048;
    std.debug.print("\n=== SPEED GATE: MoE gate+up [{d}, {d}, {d}], top 8, even routing ===\n", .{ E, N, K });

    var p_tiles = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_tiles", .fast);
    defer p_tiles.deinit();
    for ([_]usize{ 4, 5, 8 }) |bits| {
        for ([_]usize{ 256, 512, 768, 1024, 1536, 2048 }) |M| {
            if (M > max_m) continue;
            const cnt = M * 8 / E;
            for (MOE_TILES) |tile| {
                const t = try timeMoeGateUp(alloc, ctx, hsaco, bump, p_tiles, tile, bits, K, M);
                const ops = 2.0 * @as(f64, @floatFromInt(M * 8 * N * K));
                std.debug.print("  HINT{d} M={d:4} ({d:3} rows/exp), BM={d:2}, _i8{s:<14}: {d:7.1}us ({d:.2} TOPS), worklist {d:.1}us\n", .{ bits, M, cnt, tile.bm, tile.suffix, t.gemm_us, ops / t.gemm_us / 1.0e6, t.list_us });
            }
        }
    }
}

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
    const d_wm = try bump.alloc(if (bits == 8) 64 else E * N * n_blk * 16);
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

    const arena_bytes: usize = if (do_bench) 768 * 1024 * 1024 else 512 * 1024 * 1024;
    var arena = try ctx.createArena(arena_bytes);
    defer arena.deinit();
    var bump: ArenaBump = .{ .arena = &arena, .cap = arena_bytes };

    try testHsacoDescriptors(hsaco);
    try testUnpackAll30848(alloc, &ctx, hsaco, &bump);
    try testRotAuxAll(alloc, &ctx, hsaco, &bump);
    try testGemvQ8All(alloc, &ctx, hsaco, &bump);
    try testHcUpMixAll(alloc, &ctx, hsaco, &bump);
    try testMoeDecQ8All(alloc, &ctx, hsaco, &bump);
    try testWmmaAll(alloc, &ctx, hsaco, &bump);
    try testGpuMutants(alloc, &ctx, hsaco, &bump);
    try testHfGdnParity(alloc, &ctx, hsaco, &bump);
    if (do_bench) {
        try runSpeedGate(alloc, &ctx, hsaco, &bump, max_m);
    }
    std.debug.print("\nALL RDNA HINT2-8 HARDWARE GATES PASSED (121/121 kernels verified)!\n", .{});
}
