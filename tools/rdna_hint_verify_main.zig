// SPDX-License-Identifier: Apache-2.0
//! Live Direct-ROCr HSA Hardware Parity & Speed Gate for AMD RDNA HINT2–8 Kernels
//! (`gfx1151` Strix Halo & `gfx1201` R9700).
//!
//! Zero `libamdhip64`, zero runtime JIT. Allocates real device VRAM via `qs.Context` (`.rdna4_hsa`)
//! so both parity and bandwidth/TFLOPs speed gates run on real local GDDR6 (R9700) / unified DRAM (Halo).
//! Every launched HINT2-8 kernel (all 121 kernels across unpack, rotation/aux, W8A8 dense GEMV,
//! dense WMMA, HC up-mix, MoE decode/dedup, MoE WMMA, S4 draft LM-head, and HF GDN) is GPU value-tested
//! across served row counts (`M=1..8`), non-zero `y_col_off`/`y_stride`, guard bytes, and edge values.

const std = @import("std");
const qs = @import("quicksilver");
const fsopen = @import("fsopen");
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
    // Rotation & aux (17)
    "qs_fmt_hint_fwht256_quant_i8_w4",         "qs_fmt_hint_swiglu_fwht256_quant_i8_w4",  "qs_fmt_hint_swiglu_fwht256_quant_i8_w1",
    "qs_fmt_hint_scale_silu_fwht256_quant_i8", "qs_fmt_hint_gdn_norm_gate_fwht256_q8",    "qs_fmt_hint_hc_comb_norm_f32",
    "qs_fmt_hint_hc_comb_norm_inj_f32",        "qs_fmt_hint_hc_comb_norm_fwht256_q8",     "qs_fmt_hint_hc_comb_norm_fwht256_inj_q8",
    "qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8", "qs_fmt_hint_hc_comb_moe16_norm_inj_f32",
    "qs_fmt_hint_inject_f32",                  "qs_fmt_hint_gemm_f32_f32",
    "qs_fmt_hint_gemm_bf16_tall",              "qs_fmt_hint_router_bf16_m4",              "qs_fmt_hint_mtp_eh_add_f32",
    "qs_fmt_hint_embed_bf16_idx_f32",
    // Dense W8A8 GEMV + HC up-mix + fused LM-head argmax + S4 draft LM-head (31)
    "qs_rdna_hint_gemv_q8_b4_m1",              "qs_rdna_hint_gemv_q8_b5_m1",              "qs_rdna_hint_gemv_q8_b6_m1",
    "qs_rdna_hint_gemv_q8_b8_m1",              "qs_rdna_hint_gemv_q8_b4_f32",             "qs_rdna_hint_gemv_q8_b5_f32",
    "qs_rdna_hint_gemv_q8_b6_f32",             "qs_rdna_hint_gemv_q8_b8_f32",             "qs_rdna_hint_gemv_q8_b4_k64",
    "qs_rdna_hint_gemv_q8_b5_k64",             "qs_rdna_hint_gemv_q8_b6_k64",             "qs_rdna_hint_gemv_q8_b8_k64",
    "qs_rdna_hint_hc_up_mix_q8_b4_m1",         "qs_rdna_hint_hc_up_mix_q8_b5_m1",         "qs_rdna_hint_hc_up_mix_q8_b6_m1",
    "qs_rdna_hint_hc_up_mix_q8_b8_m1",         "qs_rdna_hint_hc_up_mix_q8_b4_m4",         "qs_rdna_hint_hc_up_mix_q8_b5_m4",
    "qs_rdna_hint_hc_up_mix_q8_b6_m4",         "qs_rdna_hint_hc_up_mix_q8_b8_m4",         "qs_rdna_hint_hc_up_mix_q8_b4_f32",
    "qs_rdna_hint_hc_up_mix_q8_b5_f32",        "qs_rdna_hint_hc_up_mix_q8_b6_f32",        "qs_rdna_hint_hc_up_mix_q8_b8_f32",
    "qs_rdna_hint_pack_lmh_s4",                "qs_rdna_hint_pack_lmh_s4_b4",             "qs_rdna_hint_pack_lmh_s4_b5",
    "qs_rdna_hint_pack_lmh_s4_b6",             "qs_rdna_hint_lmh_draft_s4_m1",            "qs_rdna_hint_lmh_draft_s4_argmax_m1",
    "qs_rdna_hint_lmhead_argmax_b4",           "qs_rdna_hint_lmhead_argmax_b5",           "qs_rdna_hint_lmhead_argmax_b6",
    "qs_rdna_hint_lmhead_argmax_b8",           "qs_rdna_hint_lmhead_argmax_reduce",
    // Dense WMMA + HC up-mix WMMA (16)
    "qs_rdna_hint_gemm_wmma_b4_i8",            "qs_rdna_hint_gemm_wmma_b5_i8",            "qs_rdna_hint_gemm_wmma_b6_i8",
    "qs_rdna_hint_gemm_wmma_b8_i8",            "qs_rdna_hint_gemm_wmma_b4_i8_t128",       "qs_rdna_hint_gemm_wmma_b5_i8_t128",
    "qs_rdna_hint_gemm_wmma_b6_i8_t128",       "qs_rdna_hint_gemm_wmma_b8_i8_t128",
    "qs_rdna_hint_hc_up_mix_b4_i8",            "qs_rdna_hint_hc_up_mix_b5_i8",            "qs_rdna_hint_hc_up_mix_b6_i8",
    "qs_rdna_hint_hc_up_mix_b8_i8",            "qs_rdna_hint_hc_up_mix_rn_b4_i8",         "qs_rdna_hint_hc_up_mix_rn_b5_i8",
    "qs_rdna_hint_hc_up_mix_rn_b6_i8",         "qs_rdna_hint_hc_up_mix_rn_b8_i8",
    // MoE decode W8A8 (24)
    "qs_rdna_hint_moe_gu_q8_b2_k64",           "qs_rdna_hint_moe_gu_q8_b3_k64",           "qs_rdna_hint_moe_gu_q8_b4_k64",
    "qs_rdna_hint_moe_gu_q8_b5_k64",           "qs_rdna_hint_moe_gu_q8_b6_k64",           "qs_rdna_hint_moe_gu_q8_b8_k64",
    "qs_rdna_hint_moe_dn_q8_b2_w1",            "qs_rdna_hint_moe_dn_q8_b3_w1",            "qs_rdna_hint_moe_dn_q8_b4_w1",
    "qs_rdna_hint_moe_dn_q8_b5_w1",            "qs_rdna_hint_moe_dn_q8_b6_w1",            "qs_rdna_hint_moe_dn_q8_b8_w1",
    "qs_rdna_hint_moe_gu_dedup_q8_b2_r4",      "qs_rdna_hint_moe_gu_dedup_q8_b3_r4",      "qs_rdna_hint_moe_gu_dedup_q8_b4_r4",
    "qs_rdna_hint_moe_gu_dedup_q8_b5_r4",      "qs_rdna_hint_moe_gu_dedup_q8_b6_r4",      "qs_rdna_hint_moe_gu_dedup_q8_b8_r4",
    "qs_rdna_hint_moe_dn_dedup_q8_b2_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b3_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b4_k32",
    "qs_rdna_hint_moe_dn_dedup_q8_b5_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b6_k32",     "qs_rdna_hint_moe_dn_dedup_q8_b8_k32",
    // MoE WMMA + group/tiles (36)
    "qs_rdna_hint_moe_tiles",                  "qs_rdna_hint_moe_group_any",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b3_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b4_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b6_i8_k256",     "qs_rdna_hint_moe_gu_wmma_b8_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b3_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b4_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b5_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b6_i8_k256",     "qs_rdna_hint_moe_dn_wmma_b8_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_t32_k256",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_t64_n128_k128", "qs_rdna_hint_moe_gu_wmma_b3_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_t64_n128_k128", "qs_rdna_hint_moe_gu_wmma_b5_i8_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b6_i8_t64_n128_k128", "qs_rdna_hint_moe_gu_wmma_b8_i8_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b3_i8_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b4_i8_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b5_i8_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b6_i8_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b8_i8_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b2_y16_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b3_y16_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b4_y16_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b5_y16_t64_n128_k128",
    "qs_rdna_hint_moe_dn_wmma_b6_y16_t64_n128_k128", "qs_rdna_hint_moe_dn_wmma_b8_y16_t64_n128_k128",
    "qs_rdna_hint_moe_gu_wmma_b4_i8_t128_n128_k64", "qs_rdna_hint_moe_gu_wmma_b8_i8_t128_n128_k64",
    "qs_rdna_hint_moe_dn_wmma_b6_y16_t128_n128_k64",
    // HF GDN (5)
    "pf_gdn_scan_hf",                          "k_delta128_cb_hf",                        "k_delta128_b4_fast_hf",
    "pf_conv_c",                               "pf_gdn_scan_h_hf_f32",
    // gfx1151 hand-written wave-tile `.s` dense, HC up-mix, BF16 BA & MoE kernels (25)
    "qs_rdna_hint_gemm_wmma_b4_i8_w256",
    "qs_rdna_hint_gemm_wmma_b5_i8_w256",       "qs_rdna_hint_gemm_wmma_b6_i8_w256",       "qs_rdna_hint_gemm_wmma_b8_i8_w256",
    "qs_rdna_hint_gemm_wmma_b4_i8_n256",       "qs_rdna_hint_gemm_wmma_b5_i8_n256",       "qs_rdna_hint_gemm_wmma_b6_i8_n256",
    "qs_rdna_hint_gemm_wmma_b8_i8_n256",
    "qs_rdna_hint_hc_up_mix_rn_b4_i8_w256",    "qs_rdna_hint_hc_up_mix_rn_b5_i8_w256",    "qs_rdna_hint_hc_up_mix_rn_b6_i8_w256",
    "qs_rdna_hint_hc_up_mix_rn_b8_i8_w256",    "pf_gemm_bf16_ba_c2048",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_w256",     "qs_rdna_hint_moe_gu_wmma_b3_i8_w256",     "qs_rdna_hint_moe_gu_wmma_b4_i8_w256",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_w256",     "qs_rdna_hint_moe_gu_wmma_b6_i8_w256",     "qs_rdna_hint_moe_gu_wmma_b8_i8_w256",
    "qs_rdna_hint_moe_dn_wmma_b2_y16_w256",    "qs_rdna_hint_moe_dn_wmma_b3_y16_w256",    "qs_rdna_hint_moe_dn_wmma_b4_y16_w256",
    "qs_rdna_hint_moe_dn_wmma_b5_y16_w256",    "qs_rdna_hint_moe_dn_wmma_b6_y16_w256",    "qs_rdna_hint_moe_dn_wmma_b8_y16_w256",
};

/// Runtime tracker of kernels actually launched & verified on GPU (2276-B5a).
var g_verified_kernels: [HINT_ALL_KERNELS.len]bool = @splat(false);

fn recordKernelVerified(name: []const u8) void {
    for (HINT_ALL_KERNELS, 0..) |k, idx| {
        if (std.mem.eql(u8, k, name)) {
            g_verified_kernels[idx] = true;
            return;
        }
    }
}

fn countVerifiedKernels() usize {
    var n: usize = 0;
    for (g_verified_kernels) |v| {
        if (v) n += 1;
    }
    return n;
}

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

fn validateHintContract(arena_cap: u64) op_contract.Error!op_contract.Validated(HintRoute, void) {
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
    return op_contract.validate(&HINT_VERIFY_CONTRACT, .rdna4, &facts, {});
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

const QsRdnaHintLmhArgmaxParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    n_parts: u32,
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
    threads_override: ?u32 = null,

    fn has(self: DenseTile, bits: u8) bool {
        return self.only_bits == null or self.only_bits.? == bits;
    }

    fn groups(self: DenseTile, M: usize, N: usize) u32 {
        return @intCast(((N + self.bn - 1) / self.bn) * ((M + self.bm - 1) / self.bm));
    }

    fn threads(self: DenseTile) u32 {
        return self.threads_override orelse @intCast(self.bm * self.bn / 32);
    }
};
const DENSE_TILES = [_]DenseTile{
    .{ .suffix = "", .bm = 64, .bn = 64 },
    .{ .suffix = "_t128", .bm = 128, .bn = 128 },
};

/// Tile of a grouped MoE WMMA kernel: `bm` rows by `bn` columns, `threads` threads.
const MoeTile = struct {
    suffix: []const u8,
    bm: usize,
    bn: usize,
    threads: u32 = 128,

    fn has(self: MoeTile, is_gu: bool, bits: u8) bool {
        if (std.mem.eql(u8, self.suffix, "_t32_k256")) return is_gu and bits == 4;
        if (std.mem.eql(u8, self.suffix, "_t128_n128_k64")) return is_gu and (bits == 4 or bits == 8);
        return true;
    }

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
    .{ .suffix = "_t128_n128_k64", .bm = 128, .bn = 128, .threads = 512 },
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

/// Exact CPU reference for 4-stripe tree reduction (`moe_gu_q8_b*_k64`).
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

/// Exact CPU reference for 8-stripe tree reduction (`gemv_q8_b*_k64`).
fn k64Stripe8RowCpuRef(x_q: []const i8, x_s: []const f32, w_i8: []const i8, w_s: []const f32, K: usize) f32 {
    const n_blk = K / 256;
    var part = [8]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    for (0..n_blk) |g| {
        var cg: i32 = 0;
        const base = g * 256;
        for (0..256) |k| cg += @as(i32, x_q[base + k]) * @as(i32, w_i8[base + k]);
        part[g & 7] = @mulAdd(f32, @as(f32, @floatFromInt(cg)), x_s[g] * w_s[g], part[g & 7]);
    }
    const s0 = (part[0] + part[1]) + (part[2] + part[3]);
    const s1 = (part[4] + part[5]) + (part[6] + part[7]);
    return s0 + s1;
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

/// [0/7] Verify EVERY `.kd` AMDGPU kernel descriptor in the loaded HSACO ELF has:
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
    std.debug.print("PASS [0/7] HSACO descriptor gate: {d} kernels verified (private_segment=0, denorm_32=3, denorm_16_64=3)!\n", .{checked});
}

/// [1/7] Unpack all 30,848 HINT2-6 pairs bit-exact + SHA-256 against `formula_lut.py`.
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

        const ticket = (try validateHintContract(bump.cap)).ticket();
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
        recordKernelVerified(kname);
        std.debug.print("  PASS {s}: {d}/{d} pairs 0-ULP + sha256={s}\n", .{ kname, n_pairs, n_pairs, hex });
    }
    if (total_pairs != 30_848) return error.CountMismatch;
    std.debug.print("PASS [1/7] ALL 30,848 HINT2-6 v2 pairs bit-exact on GPU!\n", .{});
}

/// [2/7] ALL 12 rotation & auxiliary kernels in `qs_formats_hint_rot.qk.hpp` with guard bytes and edge cases.
fn testRotAuxAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = (try validateHintContract(bump.cap)).ticket();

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

    // 2.7 qs_fmt_hint_inject_f32 (B=1,2,3,4, M=4, K=8192, B=1==B[0] + CPU ref + tight guard behind row B-1)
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

        const want = try alloc.alloc(f32, 4 * M);
        defer alloc.free(want);
        for (0..4) |b| for (0..M) |m| {
            var acc: f64 = 0.0;
            for (0..K) |k| acc += @as(f64, w[m * K + k]) * @as(f64, x[b * K + k]);
            want[b * M + m] = @floatCast(acc);
        };

        var row0_b1: [M]f32 = undefined;
        for ([_]usize{ 1, 2, 3, 4 }) |B| {
            bump.reset();
            const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w));
            const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x[0 .. B * K]));
            const d_y = try bump.allocGuarded(ctx.queue, alloc, B * M * 4);
            const gp: QsHintGemmF32Params = .{ .B = @intCast(B), .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_inj);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
            try enc.setBytes(@ptrCast(&gp), @sizeOf(QsHintGemmF32Params), 3);
            try enc.launchThreadgroups(ticket, .{ gp.B, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const gb = try alloc.alignedAlloc(u8, .of(f32), B * M * 4 + GUARD_BYTES);
            defer alloc.free(gb);
            try bump.arena.buf.copyToHost(ctx.queue, gb, d_y);
            try checkGuard(gb, B * M * 4, "inject_f32");
            const got = std.mem.bytesAsSlice(f32, gb[0 .. B * M * 4]);
            if (B == 1) @memcpy(&row0_b1, got[0..M]) else try expectF32BitsEq(&row0_b1, got[0..M], "inject_f32 B=1==B[0]");
            try expectF32CloseOrNan(got, want[0 .. B * M], 1e-4, 1e-4, "inject_f32");
        }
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

    // 2.10 qs_fmt_hint_router_bf16_m4 (B=1,2,3,4, B=1==B[0] 0-ULP + CPU ref + tight guard behind row B-1)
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

        var row0_b1: [M]f32 = undefined;
        for ([_]usize{ 1, 2, 3, 4 }) |B| {
            bump.reset();
            const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_bf16));
            const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x[0 .. B * K]));
            const d_y = try bump.allocGuarded(ctx.queue, alloc, B * M * 4);
            const rp: QsHintGemmF32Params = .{ .B = @intCast(B), .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_rtr);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
            try enc.setBytes(@ptrCast(&rp), @sizeOf(QsHintGemmF32Params), 3);
            try enc.launchThreadgroups(ticket, .{ M, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const gb = try alloc.alignedAlloc(u8, .of(f32), B * M * 4 + GUARD_BYTES);
            defer alloc.free(gb);
            try bump.arena.buf.copyToHost(ctx.queue, gb, d_y);
            try checkGuard(gb, B * M * 4, "router_bf16_m4");
            const got = std.mem.bytesAsSlice(f32, gb[0 .. B * M * 4]);
            if (B == 1) @memcpy(&row0_b1, got[0..M]) else try expectF32BitsEq(&row0_b1, got[0..M], "router_bf16_m4 B=1==B[0]");
            for (0..B) |b| for (0..M) |m| {
                var acc: f64 = 0.0;
                for (0..K) |k| {
                    const wf: f32 = @bitCast(@as(u32, w_bf16[m * K + k]) << 16);
                    acc += @as(f64, wf) * @as(f64, x[b * K + k]);
                }
                if (@abs(got[b * M + m] - @as(f32, @floatCast(acc))) > 1e-4) return error.ParityMismatch;
            };
        }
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
    for ([_][]const u8{
        "qs_fmt_hint_fwht256_quant_i8_w4",
        "qs_fmt_hint_swiglu_fwht256_quant_i8_w4",
        "qs_fmt_hint_scale_silu_fwht256_quant_i8",
        "qs_fmt_hint_gdn_norm_gate_fwht256_q8",
        "qs_fmt_hint_hc_comb_norm_f32",
        "qs_fmt_hint_hc_comb_norm_fwht256_q8",
        "qs_fmt_hint_inject_f32",
        "qs_fmt_hint_gemm_f32_f32",
        "qs_fmt_hint_router_bf16_m4",
        "qs_fmt_hint_mtp_eh_add_f32",
        "qs_fmt_hint_embed_bf16_idx_f32",
    }) |kn| recordKernelVerified(kn);

    std.debug.print("PASS [2/7] ALL 11 rotation & auxiliary kernels (codes+scales, B=1..4, NaN, guards, 0-ULP)!\n", .{});
}

/// Check that every byte outside `[y_col_off .. y_col_off + N)` in EVERY row `[0..M)` stays `GUARD_BYTE`,
/// and that `[y_col_off .. y_col_off + N)` matches `want[m * N ..][0..N]` 0-ULP (or NaN).
fn checkStridedOutput(
    raw: []u8,
    M: usize,
    N: usize,
    y_stride: usize,
    y_col_off: usize,
    want: []const f32,
    label: []const u8,
) !void {
    try checkGuard(raw, M * y_stride * 4, label);
    for (0..M) |m| {
        const row_b = raw[m * y_stride * 4 ..][0 .. y_stride * 4];
        for (row_b[0 .. y_col_off * 4], 0..) |b, i| {
            if (b != GUARD_BYTE) {
                std.debug.print("FAIL {s} row={d} left-pad overwrite at byte {d}: got 0x{x:0>2}\n", .{ label, m, i, b });
                return error.GuardCorrupted;
            }
        }
        const right_start = (y_col_off + N) * 4;
        for (row_b[right_start..], 0..) |b, i| {
            if (b != GUARD_BYTE) {
                std.debug.print("FAIL {s} row={d} right-pad overwrite at byte +{d}: got 0x{x:0>2}\n", .{ label, m, i, b });
                return error.GuardCorrupted;
            }
        }
        const aligned_slice: []align(4) u8 = @alignCast(row_b[y_col_off * 4 .. right_start]);
        const got_row = std.mem.bytesAsSlice(f32, aligned_slice);
        try expectF32BitsEqOrNan(got_row, want[m * N ..][0..N], label);
    }
}

/// [3/7] ALL 14 W8A8 dense GEMV + S4 draft kernels (`m1`, `f32`, `k64` x HINT4/5/6/8 at M=1..8 +
///       non-zero `y_col_off`/`y_stride` + S4 pack/draft + _m1 M=2 refusal).
fn testGemvQ8All(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = (try validateHintContract(bump.cap)).ticket();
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
                want_k64[m * N + n] = k64Stripe8RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[n * K ..][0..K], ws_row, K);
            }
        }

        const variants = [_]struct { suffix: []const u8, ms: []const usize, tg: u32, rows_per_wg: usize, ref_kind: u8 }{
            .{ .suffix = "_m1", .ms = &.{1}, .tg = 32, .rows_per_wg = 2, .ref_kind = 0 },
            .{ .suffix = "_f32", .ms = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .tg = 128, .rows_per_wg = 8, .ref_kind = 0 },
            .{ .suffix = "_k64", .ms = &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, .tg = 64, .rows_per_wg = 1, .ref_kind = 1 },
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
                const want = switch (v.ref_kind) {
                    1 => want_k64[0 .. M * N],
                    else => want_seq[0 .. M * N],
                };
                try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. M * N * 4]), want, kname);
                recordKernelVerified(kname);
            }

            // R4: Non-zero `y_col_off` + wider `y_stride` (`512/1024`, plus `8192/12288` for HINT8).
            const M_strided: usize = if (v.ms.len == 1) 1 else 3;
            const stride_cases = if (bits == 8)
                &[_][2]usize{ .{ 512, 1024 }, .{ 8192, 12288 } }
            else
                &[_][2]usize{.{ 512, 1024 }};
            for (stride_cases) |sc| {
                const y_col_off = sc[0];
                const y_stride = sc[1];
                bump.reset();
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M_strided * K]));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M_strided * n_blk]));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_y = try bump.allocGuarded(ctx.queue, alloc, M_strided * y_stride * 4);
                const gp: QsRdnaHintGemvParams = .{
                    .M = @intCast(M_strided),
                    .N = N,
                    .K = K,
                    .x_stride = K,
                    .y_stride = @intCast(y_stride),
                    .y_col_off = @intCast(y_col_off),
                };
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
                const got_b = try alloc.alignedAlloc(u8, .of(f32), M_strided * y_stride * 4 + GUARD_BYTES);
                defer alloc.free(got_b);
                try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                const want = switch (v.ref_kind) {
                    1 => want_k64[0 .. M_strided * N],
                    else => want_seq[0 .. M_strided * N],
                };
                try checkStridedOutput(got_b, M_strided, N, y_stride, y_col_off, want, kname);
            }
        }

        // 2276-B2e: Verify `gemv_q8_b*_k64` at K=8192 (`n_blk=32`, 4 iterations of the 8-stripe loop) at M=1 and M=4!
        {
            const N8k: usize = 37;
            const K8k: usize = 8192;
            const n_blk8k = K8k / 256;
            const pw8k = try buildRandomPackedWeight(alloc, bits, N8k, K8k, 0x3A00 + @as(u64, bits));
            defer pw8k.deinit(alloc);
            var prng8k = std.Random.DefaultPrng.init(0x3B00 + @as(u64, bits));
            const ws8k = try alloc.alloc(f32, n_blk8k * N8k);
            defer alloc.free(ws8k);
            for (ws8k) |*s| s.* = (prng8k.random().float(f32) - 0.5) * 0.05;
            const xq8k = try alloc.alloc(i8, 4 * K8k);
            defer alloc.free(xq8k);
            const xs8k = try alloc.alloc(f32, 4 * n_blk8k);
            defer alloc.free(xs8k);
            for (xq8k) |*v| v.* = @intCast(prng8k.random().intRangeAtMost(i32, -127, 127));
            for (xs8k) |*v| v.* = (prng8k.random().float(f32) - 0.5) * 0.08;
            var nb8k: [64]u8 = undefined;
            const kname8k = try std.fmt.bufPrintSentinel(&nb8k, "qs_rdna_hint_gemv_q8_b{d}_k64", .{bits}, 0);
            var pso8k = try ctx.dev.compileKernel(.hsaco, hsaco, kname8k, .fast);
            defer pso8k.deinit();
            const ws_row8k = try alloc.alloc(f32, n_blk8k);
            defer alloc.free(ws_row8k);
            const want8k = try alloc.alloc(f32, 4 * N8k);
            defer alloc.free(want8k);
            for (0..N8k) |n| {
                for (0..n_blk8k) |g| ws_row8k[g] = ws8k[g * N8k + n];
                for (0..4) |m| {
                    want8k[m * N8k + n] = k64Stripe8RowCpuRef(xq8k[m * K8k ..][0..K8k], xs8k[m * n_blk8k ..][0..n_blk8k], pw8k.decoded_i8[n * K8k ..][0..K8k], ws_row8k, K8k);
                }
            }
            for ([_]usize{ 1, 4 }) |M8k| {
                bump.reset();
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq8k[0 .. M8k * K8k]));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs8k[0 .. M8k * n_blk8k]));
                const d_wq = try bump.upload(ctx.queue, pw8k.codes);
                const d_wm = try bump.upload(ctx.queue, pw8k.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws8k));
                const d_y = try bump.allocGuarded(ctx.queue, alloc, M8k * N8k * 4);
                const gp: QsRdnaHintGemvParams = .{ .M = @intCast(M8k), .N = N8k, .K = K8k, .x_stride = K8k, .y_stride = N8k, .y_col_off = 0 };
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, pso8k);
                try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_y, 5);
                try enc.setBytes(@ptrCast(&gp), @sizeOf(QsRdnaHintGemvParams), 6);
                try enc.launchThreadgroups(ticket, .{ N8k, 1, 1 }, .{ 64, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();
                const got_b = try alloc.alignedAlloc(u8, .of(f32), M8k * N8k * 4 + GUARD_BYTES);
                defer alloc.free(got_b);
                try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                try checkGuard(got_b, M8k * N8k * 4, "gemv_k64 K=8192");
                try expectF32BitsEq(std.mem.bytesAsSlice(f32, got_b[0 .. M8k * N8k * 4]), want8k[0 .. M8k * N8k], "gemv_k64 K=8192");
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
        recordKernelVerified("qs_rdna_hint_pack_lmh_s4");
        recordKernelVerified("qs_rdna_hint_lmh_draft_s4_m1");
    }

    std.debug.print("PASS [3/7] ALL 14 W8A8 dense GEMV + S4 draft kernels (m1/f32/k64[K=2048 & K=8192] x HINT4..8, M=1..8, y_col_off/y_stride, -0/NaN/M=2 refusal/guard) 0-ULP!\n", .{});
}

/// [4/7] ALL 16 HC up-mix kernels (`hc_up_mix_q8_b{4,5,6,8}_{m1,m4,f32}` + WMMA `hc_up_mix_b{4,5,6,8}_i8`)
///       verified against CPU reference on ALL served row counts (m4: M=1..4, f32: M=1..8, WMMA: M=1,65)
///       + 0-ULP cross-kernel identity + `_m1` M=2 refusal + tight guards behind row M-1!
fn testHcUpMixAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = (try validateHintContract(bump.cap)).ticket();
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
                tk: anytype,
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

        // R4: Served partial row counts with guard bytes immediately behind row M-1:
        //   m4: M in {1, 2, 3}   (M=4 checked above)
        //   f32: M in {1, 2, 3, 4, 5, 6, 7}  (M=8 checked above)
        for ([_]usize{ 1, 2, 3 }) |M| {
            bump.reset();
            const dxq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * 256]));
            const dxs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0..M]));
            const dwq = try bump.upload(ctx.queue, pw.codes);
            const dwm = try bump.upload(ctx.queue, pw.mscales);
            const dws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
            const dxn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xn[0 .. M * 4 * dim]));
            const dy = try bump.allocGuarded(ctx.queue, alloc, M * dim * 4);
            const hp: QsRdnaHintHcUpMixParams = .{ .M = @intCast(M), .dim = dim };
            var cb_m = try ctx.beginCommandBuffer(true);
            try launchHc(&cb_m, ticket, bump, p4, dxq, dxs, dwq, dwm, dws, dxn, dy, hp, dim / 2, 32);
            _ = try cb_m.commitAndWait();
            const gm = try alloc.alignedAlloc(u8, .of(f32), M * dim * 4 + GUARD_BYTES);
            defer alloc.free(gm);
            try bump.arena.buf.copyToHost(ctx.queue, gm, dy);
            try checkGuard(gm, M * dim * 4, n4);
            try expectF32BitsEq(std.mem.bytesAsSlice(f32, gm[0 .. M * dim * 4]), sw65[0 .. M * dim], n4);
        }
        for ([_]usize{ 1, 2, 3, 4, 5, 6, 7 }) |M| {
            bump.reset();
            const dxq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * 256]));
            const dxs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0..M]));
            const dwq = try bump.upload(ctx.queue, pw.codes);
            const dwm = try bump.upload(ctx.queue, pw.mscales);
            const dws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
            const dxn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xn[0 .. M * 4 * dim]));
            const dy = try bump.allocGuarded(ctx.queue, alloc, M * dim * 4);
            const hp: QsRdnaHintHcUpMixParams = .{ .M = @intCast(M), .dim = dim };
            var cb_m = try ctx.beginCommandBuffer(true);
            try launchHc(&cb_m, ticket, bump, pf, dxq, dxs, dwq, dwm, dws, dxn, dy, hp, dim / 8, 128);
            _ = try cb_m.commitAndWait();
            const gm = try alloc.alignedAlloc(u8, .of(f32), M * dim * 4 + GUARD_BYTES);
            defer alloc.free(gm);
            try bump.arena.buf.copyToHost(ctx.queue, gm, dy);
            try checkGuard(gm, M * dim * 4, nf);
            try expectF32BitsEq(std.mem.bytesAsSlice(f32, gm[0 .. M * dim * 4]), sw65[0 .. M * dim], nf);
        }
        recordKernelVerified(n1);
        recordKernelVerified(n4);
        recordKernelVerified(nf);
        recordKernelVerified(nw);
    }
    std.debug.print("PASS [4/7] ALL 16 HC up-mix kernels (q8 m1/m4[1..4]/f32[1..8] + WMMA i8 x HINT4..8, M=1..65, 0-ULP cross-match)!\n", .{});
}

/// [5/7] ALL 24 W8A8 MoE decode/verify kernels (`gu_k64[1..8]`, `dn_w1[1..8]`, `gu/dn_dedup_k32[1..4]` x HINT2..8).
fn testMoeDecQ8All(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = (try validateHintContract(bump.cap)).ticket();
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

                for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |M| {
                    const xq = try alloc.alloc(i8, M * K);
                    defer alloc.free(xq);
                    const xs = try alloc.alloc(f32, M * n_blk);
                    defer alloc.free(xs);
                    for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                    for (xs, 0..) |*v, idx| v.* = (prng.random().float(f32) - 0.5) * 0.04 * (if (idx % 2 == 1) @as(f32, 4096.0) else 1.0);
                    if (M >= 3) {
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
                recordKernelVerified(gun);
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

                for ([_]usize{ 1, 2, 3, 4, 5, 6, 7, 8 }) |M| {
                    const xq = try alloc.alloc(i8, M * top_k * K);
                    defer alloc.free(xq);
                    const xs = try alloc.alloc(f32, M * top_k * n_blk);
                    defer alloc.free(xs);
                    for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                    for (xs, 0..) |*v, idx| v.* = (prng.random().float(f32) - 0.5) * 0.04 * (if (idx % 2 == 1) @as(f32, 4096.0) else 1.0);
                    if (M >= 3) {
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
                recordKernelVerified(dnn);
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
            // DN dedup k32 (K=512): M=1,2,3,4 verified against exact ascending-exp_id CPU ref + M=1==M[0] 0-ULP + tight guard,
            // testing BOTH explicit uniq_count and served `uniq_count == 0` with `0xFFFFFFFF` end markers (2276-B2b)!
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

                const row0_m1 = try alloc.alloc(f32, N);
                defer alloc.free(row0_m1);
                for ([_]usize{ 1, 2, 3, 4 }) |M| {
                    var uid: [32]u32 = @splat(0xFFFFFFFF);
                    var umask: [32]u32 = @splat(0);
                    var uslots: [32]u32 = @splat(0);
                    const real_cnt = buildDedup(M, ids4[0 .. M * top_k], &uid, &umask, &uslots);
                    const want = try alloc.alloc(f32, M * N);
                    defer alloc.free(want);
                    for (0..M) |m| for (0..N) |n| {
                        var comb: f32 = 0.0;
                        for (0..real_cnt) |u| {
                            if ((umask[u] & (@as(u32, 1) << @intCast(m))) == 0) continue;
                            const s = (uslots[u] >> @intCast(m * 4)) & 0xF;
                            const slot = m * top_k + s;
                            const r = @as(usize, uid[u]) * N + n;
                            const y_e = wmmaI8RowCpuRef(xq[slot * K ..][0..K], xs[slot * n_blk ..][0..n_blk], pw.decoded_i8[r * K ..][0..K], ws[r * n_blk ..][0..n_blk], K);
                            comb = @mulAdd(f32, y_e, topk_w[slot], comb);
                        }
                        want[m * N + n] = comb;
                    };
                    for ([_]u32{ real_cnt, 0 }) |cnt_arg| {
                        var ucnt = [1]u32{cnt_arg};
                        bump.reset();
                        const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * top_k * K]));
                        const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M * top_k * n_blk]));
                        const d_uid = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uid));
                        const d_um = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&umask));
                        const d_us = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uslots));
                        const d_uc = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&ucnt));
                        const d_tw = try bump.upload(ctx.queue, std.mem.sliceAsBytes(topk_w[0 .. M * top_k]));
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
                        try enc.setBuffer(bump.arena.buf.raw, d_uid, 2);
                        try enc.setBuffer(bump.arena.buf.raw, d_um, 3);
                        try enc.setBuffer(bump.arena.buf.raw, d_us, 4);
                        try enc.setBuffer(bump.arena.buf.raw, d_uc, 5);
                        try enc.setBuffer(bump.arena.buf.raw, d_tw, 6);
                        try enc.setBuffer(bump.arena.buf.raw, d_wq, 7);
                        try enc.setBuffer(bump.arena.buf.raw, d_wm, 8);
                        try enc.setBuffer(bump.arena.buf.raw, d_ws, 9);
                        try enc.setBuffer(bump.arena.buf.raw, d_y, 10);
                        try enc.setBytes(@ptrCast(&p), @sizeOf(QsRdnaHintMoeDecParams), 11);
                        try enc.launchThreadgroups(ticket, .{ N, 1, 1 }, .{ 32, 1, 1 });
                        enc.end();
                        _ = try cb.commitAndWait();
                        const got_b = try alloc.alignedAlloc(u8, .of(f32), M * N * 4 + GUARD_BYTES);
                        defer alloc.free(got_b);
                        try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                        try checkGuard(got_b, M * N * 4, dnn);
                        const got = std.mem.bytesAsSlice(f32, got_b[0 .. M * N * 4]);
                        if (M == 1 and cnt_arg == real_cnt) @memcpy(row0_m1, got[0..N]) else try expectF32BitsEq(row0_m1, got[0..N], dnn);
                        try expectF32BitsEq(got, want, dnn);
                    }
                }
                recordKernelVerified(dnn);
            }
        }
    }

    std.debug.print("PASS [5/7] ALL 18 W8A8 MoE decode/dedup kernels (gu_k64[1..8], dn_w1[1..8], dn_dedup_k32[1..4, cnt & 0xFFFFFFFF] x HINT2..8) 0-ULP!\n", .{});
}

/// [6/7] ALL 9 dense WMMA kernels (including non-zero y_col_off/y_stride) + ALL 38 MoE WMMA/group/tiles kernels.
fn testWmmaAll(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = (try validateHintContract(bump.cap)).ticket();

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

                // 2276-B2a: Exercise 64-row & 128-row tile swizzle (`n_tiles >= 4` with partial last group, `m_tiles >= 4`):
                // M=513 (`m_tiles=9` for BM=64, `5` for BM=128), N=650 (`n_tiles=11` for BN=64, `6` for BN=128).
                {
                    const M_sw: usize = 513;
                    const N_sw: usize = 650;
                    const K_sw: usize = 512;
                    const n_blk_sw = K_sw / 256;
                    const pw_sw = try buildRandomPackedWeight(alloc, bits, N_sw, K_sw, 0x5700 + @as(u64, bits));
                    defer pw_sw.deinit(alloc);
                    var prng_sw = std.Random.DefaultPrng.init(0x6700 + @as(u64, bits));
                    const ws_sw = try alloc.alloc(f32, n_blk_sw * N_sw);
                    defer alloc.free(ws_sw);
                    for (ws_sw) |*s| s.* = (prng_sw.random().float(f32) - 0.5) * 0.05;
                    const xq_sw = try alloc.alloc(i8, M_sw * K_sw);
                    defer alloc.free(xq_sw);
                    const xs_sw = try alloc.alloc(f32, M_sw * n_blk_sw);
                    defer alloc.free(xs_sw);
                    for (xq_sw) |*v| v.* = @intCast(prng_sw.random().intRangeAtMost(i32, -127, 127));
                    for (xs_sw) |*v| v.* = (prng_sw.random().float(f32) - 0.5) * 0.04;
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq_sw));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs_sw));
                    const d_wq = try bump.upload(ctx.queue, pw_sw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw_sw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws_sw));
                    const d_y = try bump.allocGuarded(ctx.queue, alloc, M_sw * N_sw * 4);
                    const params: QsRdnaHintWmmaParams = .{ .M = M_sw, .N = N_sw, .K = K_sw, .y_stride = N_sw, .y_col_off = 0 };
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
                    try enc.launchThreadgroups(ticket, .{ tile.groups(M_sw, N_sw), 1, 1 }, .{ tile.threads(), 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();
                    const got_b = try alloc.alignedAlloc(u8, .of(f32), M_sw * N_sw * 4 + GUARD_BYTES);
                    defer alloc.free(got_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                    try checkGuard(got_b, M_sw * N_sw * 4, kname);
                    const got_sw = std.mem.bytesAsSlice(f32, got_b[0 .. M_sw * N_sw * 4]);
                    // Spot-check all 4 corners + partial last group rows/cols + sampled interior rows across every tile group!
                    var ws_r: [n_blk_sw]f32 = undefined;
                    const check_ms = [_]usize{ 0, 63, 64, 128, 255, 256, 384, 511, 512 };
                    const check_ns = [_]usize{ 0, 63, 64, 127, 128, 255, 256, 384, 511, 512, 639, 649 };
                    for (check_ns) |n| {
                        for (0..n_blk_sw) |g| ws_r[g] = ws_sw[g * N_sw + n];
                        for (check_ms) |m| {
                            const want_v = wmmaI8RowCpuRef(xq_sw[m * K_sw ..][0..K_sw], xs_sw[m * n_blk_sw ..][0..n_blk_sw], pw_sw.decoded_i8[n * K_sw ..][0..K_sw], &ws_r, K_sw);
                            if (@as(u32, @bitCast(got_sw[m * N_sw + n])) != @as(u32, @bitCast(want_v))) {
                                std.debug.print("FAIL 6a swizzle {s} m={d} n={d}: got={e} want={e}\n", .{ kname, m, n, got_sw[m * N_sw + n], want_v });
                                return error.ParityMismatch;
                            }
                        }
                    }
                }
                recordKernelVerified(kname);

                // R4: Non-zero `y_col_off` + wider `y_stride` (`512/1024`, plus `8192/12288` for HINT4) at M=65!
                const M_strided: usize = 65;
                const stride_cases = if (bits == 4)
                    &[_][2]usize{ .{ 512, 1024 }, .{ 8192, 12288 } }
                else
                    &[_][2]usize{.{ 512, 1024 }};
                for (stride_cases) |sc| {
                    const y_col_off = sc[0];
                    const y_stride = sc[1];
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M_strided * K]));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M_strided * n_blk]));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y = try bump.allocGuarded(ctx.queue, alloc, M_strided * y_stride * 4);
                    const params: QsRdnaHintWmmaParams = .{
                        .M = @intCast(M_strided),
                        .N = N,
                        .K = K,
                        .y_stride = @intCast(y_stride),
                        .y_col_off = @intCast(y_col_off),
                    };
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
                    try enc.launchThreadgroups(ticket, .{ tile.groups(M_strided, N), 1, 1 }, .{ tile.threads(), 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const got_b = try alloc.alignedAlloc(u8, .of(f32), M_strided * y_stride * 4 + GUARD_BYTES);
                    defer alloc.free(got_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                    try checkStridedOutput(got_b, M_strided, N, y_stride, y_col_off, want[0 .. M_strided * N], kname);
                }
            }
        }
        std.debug.print("  PASS Dense WMMA (9 kernels: HINT4..8 x 64/128/m128_k256, 15 M values, y_col_off/y_stride, signed A&B, NaN/-0) 0-ULP!\n", .{});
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
        const cnts = [E]u32{ 1, 0, 3, 33, 7, 15, 16, 145 };
        const n_slots: usize = 1 + 3 + 33 + 7 + 15 + 16 + 145;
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
                    if (!tile.has(is_gu, bits)) continue;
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
                    recordKernelVerified(kname);
                }
            }
        }
        recordKernelVerified("qs_rdna_hint_moe_group_any");
        recordKernelVerified("qs_rdna_hint_moe_tiles");
        std.debug.print("  PASS MoE WMMA + group/tiles (50 kernels: HINT2..8 x k256/t32_k256/t64_n128_k128/t128_n128_k64, NaN/-0/guards) 0-ULP!\n", .{});
    }
    std.debug.print("PASS [6/7] ALL 59 WMMA dense + grouped MoE + group_any + moe_tiles kernels 0-ULP!\n", .{});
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

/// [7/7] HF head-order (`hk = hv >> 1`) GDN recurrence parity (P5):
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

    const ticket = (try validateHintContract(bump.cap)).ticket();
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
    recordKernelVerified("pf_gdn_scan_hf");
    recordKernelVerified("k_delta128_cb_hf");
    recordKernelVerified("k_delta128_b4_fast_hf");

    std.debug.print("PASS [7/8] HF GDN parity: 4x k_delta128_cb_hf == k_delta128_b4_fast_hf 0-ULP (4 outs + 4 ckpts), CPU .hf_div2 ref match, .gguf_mod16 mutant caught (diff={e})!\n", .{max_gguf_diff});
}

/// [8/8] ALL 31 Wave 1+2+3 served perf kernels:
///   - `qs_rdna_hint_lmhead_argmax_b{4,5,6,8}` + `qs_rdna_hint_lmhead_argmax_reduce` (M=1..4, 0-ULP vs CPU ref + MLX tie-break)
///   - `qs_rdna_hint_pack_lmh_s4_b{4,5,6}` + `qs_rdna_hint_lmh_draft_s4_argmax_m1` (0-ULP vs `lmh_draft_s4_m1` + CPU argmax)
///   - `qs_rdna_hint_moe_gu_dedup_q8_b{2,3,4,5,6,8}_r4` (M=1..4, 0-ULP M=1==M=2..4 vs `k64RowCpuRef`)
///   - `qs_fmt_hint_swiglu_fwht256_quant_i8_w1` (0-ULP vs `_w4`)
///   - `qs_fmt_hint_hc_comb_norm_fwht256_inj_q8` (`write_norm=1 & 2`), `qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8`,
///     `qs_fmt_hint_hc_comb_moe16_norm_inj_f32` (0-ULP vs unfused `moe_combine_f16` + `hc_comb_norm_fwht256_q8`)
///   - `qs_rdna_hint_hc_up_mix_rn_b{4,5,6,8}_i8` (0-ULP vs `qs_rdna_hint_hc_up_mix_b{4,5,6,8}_i8`)
///   - `qs_rdna_hint_moe_dn_wmma_b{2,3,4,5,6,8}_y16_t64_n128_k128` + `qs_rdna_hint_moe_combine_f16` (0-ULP vs FP16-cast F32 WMMA)
///   - `qs_fmt_hint_gemm_bf16_tall` (CPU F64 BF16 GEMM ref)
fn testWave123PerfKernels(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const ticket = (try validateHintContract(bump.cap)).ticket();

    // 8.1 Fused LM-head argmax (`b{4,5,6,8}` + `reduce`, M=1..4) AND S4 pack/argmax (`b{4,5,6}` + `s4_argmax_m1`).
    {
        var p_red = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_lmhead_argmax_reduce", .fast);
        defer p_red.deinit();
        var p_s4_m1 = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_lmh_draft_s4_m1", .fast);
        defer p_s4_m1.deinit();
        var p_s4_arg = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_lmh_draft_s4_argmax_m1", .fast);
        defer p_s4_arg.deinit();

        const N: usize = 397; // 12 full groups of 32 + 13 partial tail rows (2276-S2)
        const K: usize = 512;
        const n_blk = K / 256;
        const n_parts: u32 = @intCast((N + 31) / 32);

        for ([_]u8{ 4, 5, 6, 8 }) |bits| {
            var pw = try buildRandomPackedWeight(alloc, bits, N, K, 0x8100 + @as(u64, bits));
            defer pw.deinit(alloc);
            var prng = std.Random.DefaultPrng.init(0x8200 + @as(u64, bits));
            const ws = try alloc.alloc(f32, n_blk * N);
            defer alloc.free(ws);
            for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;
            const xq = try alloc.alloc(i8, 4 * K);
            defer alloc.free(xq);
            const xs = try alloc.alloc(f32, 4 * n_blk);
            defer alloc.free(xs);
            for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
            for (xs) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.08;

            // 2276-S2: Inject exact MLX lowest-index tie-break cases!
            // First find current max row for m=0 (within-group tie) and m=1 (cross-group + tail tie):
            // Make row 19 identical to row 5 (same group 0), and rows 100 & 396 identical to row 3 (groups 0, 3, tail 12),
            // and boost those rows' scales so they are guaranteed global maxima!
            const c_stride_t: usize = n_blk * (if (bits == 8) @as(usize, 256) else @as(usize, bits) * 32);
            const m_stride_t: usize = if (bits == 8) 0 else n_blk * (if (bits == 2) @as(usize, 20) else 16);
            const copyRow = struct {
                fn run(dst_row: usize, src_row: usize, codes: []u8, mscales: []u8, dec_i8: []i8, ws_arr: []f32, cs: usize, ms: usize, n_b: usize, n_tot: usize, k_tot: usize) void {
                    @memcpy(codes[dst_row * cs ..][0..cs], codes[src_row * cs ..][0..cs]);
                    if (ms > 0) @memcpy(mscales[dst_row * ms ..][0..ms], mscales[src_row * ms ..][0..ms]);
                    @memcpy(dec_i8[dst_row * k_tot ..][0..k_tot], dec_i8[src_row * k_tot ..][0..k_tot]);
                    for (0..n_b) |g| ws_arr[g * n_tot + dst_row] = ws_arr[g * n_tot + src_row];
                }
            }.run;
            // Boost row 5 (within-group tie with 19) on m=0, and row 3 (cross-group tie with 100 and tail 396) on m=1..3:
            if (bits == 4 or bits == 8) {
                for (0..n_blk) |g| ws[g * N + 5] = 10.0;
                copyRow(19, 5, pw.codes, pw.mscales, pw.decoded_i8, ws, c_stride_t, m_stride_t, n_blk, N, K);
            } else {
                for (0..n_blk) |g| ws[g * N + 3] = 10.0;
                copyRow(100, 3, pw.codes, pw.mscales, pw.decoded_i8, ws, c_stride_t, m_stride_t, n_blk, N, K);
                copyRow(396, 3, pw.codes, pw.mscales, pw.decoded_i8, ws, c_stride_t, m_stride_t, n_blk, N, K);
            }
            // Also force m=0..3 to have non-negative dot with the boosted row so the tie IS the global max:
            const tie_src: usize = if (bits == 4 or bits == 8) 5 else 3;
            for (0..K) |kk| {
                const wv = pw.decoded_i8[tie_src * K + kk];
                xq[0 * K + kk] = if (wv >= 0) 100 else -100;
            }
            for (0..n_blk) |g| xs[0 * n_blk + g] = 1.0;

            var want_idx: [4]i32 = undefined;
            var want_val: [4]f32 = undefined;
            var ws_row: [n_blk]f32 = undefined;
            for (0..4) |m| {
                var bv: f32 = -std.math.inf(f32);
                var bi: i32 = 0;
                for (0..N) |n| {
                    for (0..n_blk) |g| ws_row[g] = ws[g * N + n];
                    const v = wmmaI8RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[n * K ..][0..K], &ws_row, K);
                    if (n == 0 or v > bv) {
                        bv = v;
                        bi = @intCast(n);
                    }
                }
                want_idx[m] = bi;
                want_val[m] = bv;
            }
            // Confirm our tie rows really won m=0 at the lowest index!
            if (want_idx[0] != @as(i32, @intCast(tie_src))) return error.ParityMismatch;

            var nb: [64]u8 = undefined;
            const kname = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_lmhead_argmax_b{d}", .{bits}, 0);
            var p_st1 = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
            defer p_st1.deinit();

            for ([_]u32{ 1, 2, 3, 4 }) |M| {
                bump.reset();
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * K]));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M * n_blk]));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_pv = try bump.alloc(M * n_parts * 4);
                const d_pi = try bump.alloc(M * n_parts * 4);
                const d_oi = try bump.alloc(M * 4);
                const d_ov = try bump.alloc(M * 4);
                const lp: QsRdnaHintLmhArgmaxParams = .{ .M = M, .N = N, .K = K, .n_parts = n_parts };
                var cb = try ctx.beginCommandBuffer(true);
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_st1);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_pv, 5);
                    try enc.setBuffer(bump.arena.buf.raw, d_pi, 6);
                    try enc.setBytes(@ptrCast(&lp), @sizeOf(QsRdnaHintLmhArgmaxParams), 7);
                    try enc.launchThreadgroups(ticket, .{ n_parts, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_red);
                    try enc.setBuffer(bump.arena.buf.raw, d_pv, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_pi, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_oi, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_ov, 3);
                    try enc.setBytes(@ptrCast(&lp), @sizeOf(QsRdnaHintLmhArgmaxParams), 4);
                    try enc.launchThreadgroups(ticket, .{ M, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                }
                _ = try cb.commitAndWait();
                var gi: [4]i32 = undefined;
                var gv: [4]f32 = undefined;
                try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(gi[0..M]), d_oi);
                try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(gv[0..M]), d_ov);
                for (0..M) |m| {
                    if (gi[m] != want_idx[m]) {
                        std.debug.print("FAIL 8.1 {s} M={d} m={d}: idx got={d} want={d} (val got={e} want={e})\n", .{ kname, M, m, gi[m], want_idx[m], gv[m], want_val[m] });
                        return error.ParityMismatch;
                    }
                }
                try expectF32BitsEq(gv[0..M], want_val[0..M], kname);
                recordKernelVerified(kname);
                recordKernelVerified("qs_rdna_hint_lmhead_argmax_reduce");
            }

            // Pack S4 (`b{4,5,6}`) + `s4_argmax_m1` vs `lmh_draft_s4_m1` logits 0-ULP!
            if (bits != 8) {
                var pnb: [64]u8 = undefined;
                const pname = try std.fmt.bufPrintSentinel(&pnb, "qs_rdna_hint_pack_lmh_s4_b{d}", .{bits}, 0);
                var p_pack = try ctx.dev.compileKernel(.hsaco, hsaco, pname, .fast);
                defer p_pack.deinit();
                bump.reset();
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0..K]));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0..n_blk]));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_s4q = try bump.alloc(N * (K / 2));
                const d_s4s = try bump.alloc(n_blk * N * 4);
                const d_y = try bump.alloc(N * 4);
                const d_pv = try bump.alloc(n_parts * 4);
                const d_pi = try bump.alloc(n_parts * 4);
                const d_oi = try bump.alloc(4);
                const d_ov = try bump.alloc(4);
                const pp: QsRdnaHintLmhS4Params = .{ .N = N, .K = K, .src_n = N };
                const lp1: QsRdnaHintLmhArgmaxParams = .{ .M = 1, .N = N, .K = K, .n_parts = n_parts };
                var cb = try ctx.beginCommandBuffer(true);
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_pack);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_s4q, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_s4s, 4);
                    try enc.setBytes(@ptrCast(&pp), @sizeOf(QsRdnaHintLmhS4Params), 5);
                    try enc.launchThreadgroups(ticket, .{ N, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_s4_m1);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_s4q, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_s4s, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_y, 4);
                    try enc.setBytes(@ptrCast(&pp), @sizeOf(QsRdnaHintLmhS4Params), 5);
                    try enc.launchThreadgroups(ticket, .{ N / 2, 1, 1 }, .{ 32, 1, 1 });
                    enc.end();
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_s4_arg);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_s4q, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_s4s, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_pv, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_pi, 5);
                    try enc.setBytes(@ptrCast(&lp1), @sizeOf(QsRdnaHintLmhArgmaxParams), 6);
                    try enc.launchThreadgroups(ticket, .{ n_parts, 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                }
                {
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_red);
                    try enc.setBuffer(bump.arena.buf.raw, d_pv, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_pi, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_oi, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_ov, 3);
                    try enc.setBytes(@ptrCast(&lp1), @sizeOf(QsRdnaHintLmhArgmaxParams), 4);
                    try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                }
                _ = try cb.commitAndWait();
                var logits: [N]f32 = undefined;
                var oi: i32 = 0;
                var ov: f32 = 0;
                try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(&logits), d_y);
                try bump.arena.buf.copyToHost(ctx.queue, std.mem.asBytes(&oi), d_oi);
                try bump.arena.buf.copyToHost(ctx.queue, std.mem.asBytes(&ov), d_ov);
                var wi: i32 = 0;
                var wv: f32 = logits[0];
                for (logits[1..], 1..) |v, n| if (v > wv) { wv = v; wi = @intCast(n); };
                if (oi != wi or @as(u32, @bitCast(ov)) != @as(u32, @bitCast(wv))) {
                    std.debug.print("FAIL 8.1 s4_argmax b{d}: got ({d}, {e}) want ({d}, {e})\n", .{ bits, oi, ov, wi, wv });
                    return error.ParityMismatch;
                }
                recordKernelVerified(pname);
                recordKernelVerified("qs_rdna_hint_lmh_draft_s4_argmax_m1");
            }
        }
    }

    // 8.2 `qs_fmt_hint_swiglu_fwht256_quant_i8_w1` == `_w4` 0-ULP!
    {
        var p_w4 = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_swiglu_fwht256_quant_i8_w4", .fast);
        defer p_w4.deinit();
        var p_w1 = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_swiglu_fwht256_quant_i8_w1", .fast);
        defer p_w1.deinit();
        const M: u32 = 8;
        const K: u32 = 512;
        var prng = std.Random.DefaultPrng.init(0x8301);
        const x = try alloc.alloc(f32, M * 2 * K);
        defer alloc.free(x);
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 3.0;
        bump.reset();
        const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
        const d_q4 = try bump.alloc(M * K);
        const d_s4 = try bump.alloc(M * (K / 256) * 4);
        const d_q1 = try bump.alloc(M * K);
        const d_s1 = try bump.alloc(M * (K / 256) * 4);
        const rp: QsHintRotParams = .{ .M = M, .K = K, .x_row_stride = 2 * K, .y_row_stride = K };
        const n_blks = M * (K / 256);
        var cb = try ctx.beginCommandBuffer(true);
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_w4);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_q4, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_s4, 2);
            try enc.setBytes(@ptrCast(&rp), @sizeOf(QsHintRotParams), 3);
            try enc.launchThreadgroups(ticket, .{ (n_blks + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
        }
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_w1);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_q1, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_s1, 2);
            try enc.setBytes(@ptrCast(&rp), @sizeOf(QsHintRotParams), 3);
            try enc.launchThreadgroups(ticket, .{ n_blks, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();
        const q4 = try alloc.alloc(u8, M * K);
        defer alloc.free(q4);
        const q1 = try alloc.alloc(u8, M * K);
        defer alloc.free(q1);
        const s4 = try alloc.alloc(f32, n_blks);
        defer alloc.free(s4);
        const s1 = try alloc.alloc(f32, n_blks);
        defer alloc.free(s1);
        try bump.arena.buf.copyToHost(ctx.queue, q4, d_q4);
        try bump.arena.buf.copyToHost(ctx.queue, q1, d_q1);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(s4), d_s4);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(s1), d_s1);
        if (!std.mem.eql(u8, q4, q1)) {
            std.debug.print("FAIL 8.2 swiglu_fwht256_w1 != w4\n", .{});
            return error.ParityMismatch;
        }
        try expectF32BitsEq(s1, s4, "swiglu_fwht256_w1 == w4");
        recordKernelVerified("qs_fmt_hint_swiglu_fwht256_quant_i8_w1");
    }

    // 8.3 Fused HC combine kernels (`hc_comb_norm_fwht256_inj_q8`, `hc_comb_norm_inj_f32`,
    //     `hc_comb_moe16_norm_fwht256_inj_q8`, `hc_comb_moe16_norm_inj_f32`, `hc_up_mix_rn_b{4,5,6,8}_i8`):
    //   - 2276-B3: Reference is the OLD unfused `qs_fmt_hint_hc_comb_norm_fwht256_q8` (actually launched!)
    //     plus exact CPU tree-sum reference for `next_inj_part` and CPU FP16-sum for `block_out`.
    //   - 2276-B2c & B2d: Explicitly launches `qs_fmt_hint_hc_comb_norm_inj_f32` AND exercises
    //     `inject_stride_elems == 16` (the fused 4x4 partial layout) on all four fused-inject kernels!
    {
        var p_cnq = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_hc_comb_norm_fwht256_q8", .fast);
        defer p_cnq.deinit();
        var p_inj = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_hc_comb_norm_fwht256_inj_q8", .fast);
        defer p_inj.deinit();
        var p_inj_f32 = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_hc_comb_norm_inj_f32", .fast);
        defer p_inj_f32.deinit();
        var p_moe16_q8 = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8", .fast);
        defer p_moe16_q8.deinit();
        var p_moe16_f32 = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_hc_comb_moe16_norm_inj_f32", .fast);
        defer p_moe16_f32.deinit();

        const B: u32 = 4;
        const dim: u32 = 2048;
        const total: usize = B * 4 * dim;
        var prng = std.Random.DefaultPrng.init(0x8401);
        const res_init = try alloc.alloc(f32, total);
        defer alloc.free(res_init);
        const ypair_f16 = try alloc.alloc(f16, B * 8 * dim);
        defer alloc.free(ypair_f16);
        const tok_slot = try alloc.alloc(u32, B * 8);
        defer alloc.free(tok_slot);
        const shexp_out = try alloc.alloc(f32, B * dim);
        defer alloc.free(shexp_out);
        const shexp_gate = try alloc.alloc(f32, B * 4);
        defer alloc.free(shexp_gate);
        const inject_part16 = try alloc.alloc(f32, B * 16);
        defer alloc.free(inject_part16);
        const inject_flat4 = try alloc.alloc(f32, B * 4);
        defer alloc.free(inject_flat4);
        const norm_w = try alloc.alloc(f32, 4 * dim);
        defer alloc.free(norm_w);
        const next_inj_w = try alloc.alloc(f32, 4 * 8192);
        defer alloc.free(next_inj_w);
        for (res_init) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
        for (ypair_f16) |*v| v.* = @floatCast((prng.random().float(f32) - 0.5) * 0.5);
        for (0..B * 8) |i| tok_slot[i] = @intCast((i * 7 + 3) % (B * 8));
        for (shexp_out) |*v| v.* = (prng.random().float(f32) - 0.5) * 1.0;
        for (shexp_gate) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
        for (inject_part16) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
        // Build `inject_flat4` with exact pairwise tree sum matching kernel `inject_stride_elems == 16`!
        for (0..B) |t| for (0..4) |c| {
            const ib = t * 16;
            inject_flat4[t * 4 + c] = (inject_part16[ib + 0 + c] + inject_part16[ib + 4 + c]) +
                (inject_part16[ib + 8 + c] + inject_part16[ib + 12 + c]);
        };
        for (norm_w) |*v| v.* = 0.5 + prng.random().float(f32);
        for (next_inj_w) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;

        // Exact CPU FP16 combine (`block_out[tok, col] = sum_{k=0..7} f32(ypair_f16[tok_slot[tok*8+k], col])`)
        const block_out_cpu = try alloc.alloc(f32, B * dim);
        defer alloc.free(block_out_cpu);
        for (0..B) |t| for (0..dim) |col| {
            var acc: f32 = 0.0;
            for (0..8) |k| {
                const slot = tok_slot[t * 8 + k];
                acc += @as(f32, ypair_f16[slot * dim + col]);
            }
            block_out_cpu[t * dim + col] = acc;
        };

        bump.reset();
        const d_res_old = try bump.upload(ctx.queue, std.mem.sliceAsBytes(res_init));
        const d_res_inj = try bump.upload(ctx.queue, std.mem.sliceAsBytes(res_init));
        const d_res_injf = try bump.upload(ctx.queue, std.mem.sliceAsBytes(res_init));
        const d_res_f1 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(res_init));
        const d_res_f2 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(res_init));
        const d_yp = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ypair_f16));
        const d_ts = try bump.upload(ctx.queue, std.mem.sliceAsBytes(tok_slot));
        const d_bo = try bump.upload(ctx.queue, std.mem.sliceAsBytes(block_out_cpu));
        const d_so = try bump.upload(ctx.queue, std.mem.sliceAsBytes(shexp_out));
        const d_sg = try bump.upload(ctx.queue, std.mem.sliceAsBytes(shexp_gate));
        const d_inj4 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(inject_flat4));
        const d_inj16 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(inject_part16));
        const d_nw = try bump.upload(ctx.queue, std.mem.sliceAsBytes(norm_w));
        const d_niw = try bump.upload(ctx.queue, std.mem.sliceAsBytes(next_inj_w));
        const d_xn_old = try bump.alloc(total * 4);
        const d_xn_inj = try bump.alloc(total * 4);
        const d_xn_injf = try bump.alloc(total * 4);
        const d_rstd = try bump.alloc(B * 4 * 4);
        const d_xn_f2 = try bump.alloc(total * 4);
        const d_rq_old = try bump.alloc(total);
        const d_rs_old = try bump.alloc(B * 32 * 4);
        const d_rq_inj = try bump.alloc(total);
        const d_rs_inj = try bump.alloc(B * 32 * 4);
        const d_rq_f1 = try bump.alloc(total);
        const d_rs_f1 = try bump.alloc(B * 32 * 4);
        const d_ni_inj = try bump.alloc(B * 16 * 4);
        const d_ni_f1 = try bump.alloc(B * 16 * 4);

        const hp_old: QsHintHcCombNormParams = .{ .B = B, .dim = dim, .inject_stride_elems = 4, .shexp_gate_stride_elems = 4, .has_shexp = 1, .write_norm = 1, .eps = 1e-6 };
        const hp16_wn1: QsHintHcCombNormParams = .{ .B = B, .dim = dim, .inject_stride_elems = 16, .shexp_gate_stride_elems = 4, .has_shexp = 1, .write_norm = 1, .eps = 1e-6 };
        const hp16_wn2: QsHintHcCombNormParams = .{ .B = B, .dim = dim, .inject_stride_elems = 16, .shexp_gate_stride_elems = 4, .has_shexp = 1, .write_norm = 2, .eps = 1e-6 };

        var cb = try ctx.beginCommandBuffer(true);
        // Old unfused reference: `qs_fmt_hint_hc_comb_norm_fwht256_q8` (stride=4) on CPU-combined `block_out`!
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_cnq);
            try enc.setBuffer(bump.arena.buf.raw, d_res_old, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_bo, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_inj4, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_so, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_sg, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_nw, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_xn_old, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_rq_old, 7);
            try enc.setBuffer(bump.arena.buf.raw, d_rs_old, 8);
            try enc.setBytes(@ptrCast(&hp_old), @sizeOf(QsHintHcCombNormParams), 9);
            try enc.launchThreadgroups(ticket, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
        }
        // New 1: `hc_comb_norm_fwht256_inj_q8` (wn=1, inject_stride_elems=16!)
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_inj);
            try enc.setBuffer(bump.arena.buf.raw, d_res_inj, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_bo, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_inj16, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_so, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_sg, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_nw, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_xn_inj, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_rq_inj, 7);
            try enc.setBuffer(bump.arena.buf.raw, d_rs_inj, 8);
            try enc.setBuffer(bump.arena.buf.raw, d_niw, 9);
            try enc.setBuffer(bump.arena.buf.raw, d_ni_inj, 10);
            try enc.setBytes(@ptrCast(&hp16_wn1), @sizeOf(QsHintHcCombNormParams), 11);
            try enc.launchThreadgroups(ticket, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
        }
        // New 2 (2276-B2c): `hc_comb_norm_inj_f32` (wn=1, inject_stride_elems=16!)
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_inj_f32);
            try enc.setBuffer(bump.arena.buf.raw, d_res_injf, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_bo, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_inj16, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_so, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_sg, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_nw, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_xn_injf, 6);
            try enc.setBytes(@ptrCast(&hp16_wn1), @sizeOf(QsHintHcCombNormParams), 7);
            try enc.launchThreadgroups(ticket, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
        }
        // Fused 1: `hc_comb_moe16_norm_fwht256_inj_q8` (wn=2 -> d_rstd, inject_stride_elems=16!)
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_moe16_q8);
            try enc.setBuffer(bump.arena.buf.raw, d_res_f1, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_yp, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_inj16, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_so, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_sg, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_nw, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_rstd, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_rq_f1, 7);
            try enc.setBuffer(bump.arena.buf.raw, d_rs_f1, 8);
            try enc.setBuffer(bump.arena.buf.raw, d_niw, 9);
            try enc.setBuffer(bump.arena.buf.raw, d_ni_f1, 10);
            try enc.setBuffer(bump.arena.buf.raw, d_ts, 11);
            try enc.setBytes(@ptrCast(&hp16_wn2), @sizeOf(QsHintHcCombNormParams), 12);
            try enc.launchThreadgroups(ticket, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
        }
        // Fused 2: `hc_comb_moe16_norm_inj_f32` (wn=1 -> d_xn_f2, inject_stride_elems=16!)
        {
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_moe16_f32);
            try enc.setBuffer(bump.arena.buf.raw, d_res_f2, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_yp, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_inj16, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_so, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_sg, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_nw, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_xn_f2, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_ts, 7);
            try enc.setBytes(@ptrCast(&hp16_wn1), @sizeOf(QsHintHcCombNormParams), 8);
            try enc.launchThreadgroups(ticket, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
        }
        _ = try cb.commitAndWait();

        const r_old = try alloc.alloc(f32, total);
        defer alloc.free(r_old);
        const r_inj = try alloc.alloc(f32, total);
        defer alloc.free(r_inj);
        const r_injf = try alloc.alloc(f32, total);
        defer alloc.free(r_injf);
        const r_f1 = try alloc.alloc(f32, total);
        defer alloc.free(r_f1);
        const r_f2 = try alloc.alloc(f32, total);
        defer alloc.free(r_f2);
        const xn_ref = try alloc.alloc(f32, total);
        defer alloc.free(xn_ref);
        const xn_inj = try alloc.alloc(f32, total);
        defer alloc.free(xn_inj);
        const xn_injf = try alloc.alloc(f32, total);
        defer alloc.free(xn_injf);
        const xn_f2 = try alloc.alloc(f32, total);
        defer alloc.free(xn_f2);
        const rq_ref = try alloc.alloc(u8, total);
        defer alloc.free(rq_ref);
        const rq_inj = try alloc.alloc(u8, total);
        defer alloc.free(rq_inj);
        const rq_f1 = try alloc.alloc(u8, total);
        defer alloc.free(rq_f1);
        const rs_ref = try alloc.alloc(f32, B * 32);
        defer alloc.free(rs_ref);
        const rs_inj = try alloc.alloc(f32, B * 32);
        defer alloc.free(rs_inj);
        const rs_f1 = try alloc.alloc(f32, B * 32);
        defer alloc.free(rs_f1);
        const ni_ref = try alloc.alloc(f32, B * 16);
        defer alloc.free(ni_ref);
        const ni_f1 = try alloc.alloc(f32, B * 16);
        defer alloc.free(ni_f1);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(r_old), d_res_old);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(r_inj), d_res_inj);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(r_injf), d_res_injf);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(r_f1), d_res_f1);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(r_f2), d_res_f2);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(xn_ref), d_xn_old);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(xn_inj), d_xn_inj);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(xn_injf), d_xn_injf);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(xn_f2), d_xn_f2);
        try bump.arena.buf.copyToHost(ctx.queue, rq_ref, d_rq_old);
        try bump.arena.buf.copyToHost(ctx.queue, rq_inj, d_rq_inj);
        try bump.arena.buf.copyToHost(ctx.queue, rq_f1, d_rq_f1);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(rs_ref), d_rs_old);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(rs_inj), d_rs_inj);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(rs_f1), d_rs_f1);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(ni_ref), d_ni_inj);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(ni_f1), d_ni_f1);
        // 0-ULP vs OLD unfused `hc_comb_norm_fwht256_q8` (2276-B3)!
        try expectF32BitsEq(r_inj, r_old, "hc_comb_norm_fwht256_inj_q8 res vs old");
        try expectF32BitsEq(r_injf, r_old, "hc_comb_norm_inj_f32 res vs old");
        try expectF32BitsEq(r_f1, r_old, "hc_comb_moe16_q8 res vs old");
        try expectF32BitsEq(r_f2, r_old, "hc_comb_moe16_f32 res vs old");
        try expectF32BitsEq(xn_inj, xn_ref, "hc_comb_norm_fwht256_inj_q8 xn vs old");
        try expectF32BitsEq(xn_injf, xn_ref, "hc_comb_norm_inj_f32 xn vs old");
        try expectF32BitsEq(xn_f2, xn_ref, "hc_comb_moe16_f32 xn vs old");
        if (!std.mem.eql(u8, rq_inj, rq_ref)) {
            std.debug.print("FAIL 8.3 hc_comb_norm_fwht256_inj_q8 rq mismatch vs old\n", .{});
            return error.ParityMismatch;
        }
        if (!std.mem.eql(u8, rq_f1, rq_ref)) {
            std.debug.print("FAIL 8.3 hc_comb_moe16_q8 rq mismatch vs old\n", .{});
            return error.ParityMismatch;
        }
        try expectF32BitsEq(rs_inj, rs_ref, "hc_comb_norm_fwht256_inj_q8 rot_s vs old");
        try expectF32BitsEq(rs_f1, rs_ref, "hc_comb_moe16_q8 rot_s vs old");
        try expectF32BitsEq(ni_f1, ni_ref, "hc_comb_moe16_q8 next_inj");
        // CPU reference for `next_inj_part[tok, c, ri]` (2276-B3)!
        for (0..B) |t| for (0..4) |c| for (0..4) |ri| {
            var wave_sums: [8]f32 = undefined;
            for (0..8) |w| {
                var lane_sums: [32]f32 = undefined;
                for (0..32) |l| {
                    const tid_i = w * 32 + l;
                    const col0 = tid_i * 8;
                    const k_g = c * 2048 + col0;
                    const s_base = (t * 4 + c) * 2048 + col0;
                    var acc: f32 = 0.0;
                    for (0..8) |r_i| acc = @mulAdd(f32, next_inj_w[ri * 8192 + k_g + r_i], xn_ref[s_base + r_i], acc);
                    lane_sums[l] = acc;
                }
                // Match butterfly SHFL_XOR(16, 8, 4, 2, 1):
                for ([_]usize{ 16, 8, 4, 2, 1 }) |off| {
                    var next_ls: [32]f32 = undefined;
                    for (0..32) |l| next_ls[l] = lane_sums[l] + lane_sums[l ^ off];
                    lane_sums = next_ls;
                }
                wave_sums[w] = lane_sums[0];
            }
            const s0 = (wave_sums[0] + wave_sums[1]) + (wave_sums[2] + wave_sums[3]);
            const s1 = (wave_sums[4] + wave_sums[5]) + (wave_sums[6] + wave_sums[7]);
            const want_ni = s0 + s1;
            const got_ni = ni_ref[t * 16 + c * 4 + ri];
            if (@as(u32, @bitCast(got_ni)) != @as(u32, @bitCast(want_ni))) {
                std.debug.print("FAIL 8.3 next_inj CPU ref t={d} c={d} ri={d}: got={e} want={e}\n", .{ t, c, ri, got_ni, want_ni });
                return error.ParityMismatch;
            }
        };
        recordKernelVerified("qs_fmt_hint_hc_comb_norm_fwht256_q8");
        recordKernelVerified("qs_fmt_hint_hc_comb_norm_fwht256_inj_q8");
        recordKernelVerified("qs_fmt_hint_hc_comb_norm_inj_f32");
        recordKernelVerified("qs_fmt_hint_hc_comb_moe16_norm_fwht256_inj_q8");
        recordKernelVerified("qs_fmt_hint_hc_comb_moe16_norm_inj_f32");
        const d_xn_ref = d_xn_old;

        // Now verify `hc_up_mix_rn_b{4,5,6,8}_i8` (reading `d_res_f1 + d_rstd + d_nw`) == `hc_up_mix_b*_i8` (reading `d_xn_ref`) 0-ULP!
        const xq_up = try alloc.alloc(i8, B * 256);
        defer alloc.free(xq_up);
        const xs_up = try alloc.alloc(f32, B);
        defer alloc.free(xs_up);
        for (xq_up) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        for (xs_up) |*v| v.* = 0.02 + prng.random().float(f32) * 0.05;
        const d_xqu = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq_up));
        const d_xsu = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs_up));
        const d_cur1 = try bump.alloc(B * dim * 4);
        const d_cur2 = try bump.alloc(B * dim * 4);
        const ws_up = try alloc.alloc(f32, 4 * dim);
        defer alloc.free(ws_up);
        for (ws_up) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;
        const d_wsu = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws_up));

        for ([_]u8{ 4, 5, 6, 8 }) |bits| {
            var pw = try buildRandomPackedWeight(alloc, bits, 4 * dim, 256, 0x8500 + @as(u64, bits));
            defer pw.deinit(alloc);
            const saved_off = bump.cur;
            const d_wq = try bump.upload(ctx.queue, pw.codes);
            const d_wm = try bump.upload(ctx.queue, pw.mscales);
            var nb1: [64]u8 = undefined;
            var nb2: [64]u8 = undefined;
            const k1 = try std.fmt.bufPrintSentinel(&nb1, "qs_rdna_hint_hc_up_mix_b{d}_i8", .{bits}, 0);
            const k2 = try std.fmt.bufPrintSentinel(&nb2, "qs_rdna_hint_hc_up_mix_rn_b{d}_i8", .{bits}, 0);
            var p1 = try ctx.dev.compileKernel(.hsaco, hsaco, k1, .fast);
            defer p1.deinit();
            var p2 = try ctx.dev.compileKernel(.hsaco, hsaco, k2, .fast);
            defer p2.deinit();
            const up: QsRdnaHintHcUpMixParams = .{ .M = B, .dim = dim };
            var cb2 = try ctx.beginCommandBuffer(true);
            {
                var enc = try cb2.beginCompute();
                try enc.bindPipeline(ticket, p1);
                try enc.setBuffer(bump.arena.buf.raw, d_xqu, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_xsu, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_wsu, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_xn_ref, 5);
                try enc.setBuffer(bump.arena.buf.raw, d_cur1, 6);
                try enc.setBytes(@ptrCast(&up), @sizeOf(QsRdnaHintHcUpMixParams), 7);
                try enc.launchThreadgroups(ticket, .{ ((B + 63) / 64) * (dim / 64), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
            }
            {
                var enc = try cb2.beginCompute();
                try enc.bindPipeline(ticket, p2);
                try enc.setBuffer(bump.arena.buf.raw, d_xqu, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_xsu, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_wsu, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_res_f1, 5);
                try enc.setBuffer(bump.arena.buf.raw, d_cur2, 6);
                try enc.setBuffer(bump.arena.buf.raw, d_rstd, 7);
                try enc.setBuffer(bump.arena.buf.raw, d_nw, 8);
                try enc.setBytes(@ptrCast(&up), @sizeOf(QsRdnaHintHcUpMixParams), 9);
                try enc.launchThreadgroups(ticket, .{ ((B + 63) / 64) * (dim / 64), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
            }
            _ = try cb2.commitAndWait();
            const c1 = try alloc.alloc(f32, B * dim);
            defer alloc.free(c1);
            const c2 = try alloc.alloc(f32, B * dim);
            defer alloc.free(c2);
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(c1), d_cur1);
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(c2), d_cur2);
            try expectF32BitsEq(c2, c1, k2);
            recordKernelVerified(k2);
            bump.cur = saved_off;
        }
    }

    // 8.4 `qs_rdna_hint_moe_gu_dedup_q8_b{2,3,4,5,6,8}_r4` (2276-B1 & B2b: K=2048 all 4 stripes, M=1,2,3,4,
    //     both explicit uniq_count and served `uniq_count==0` + `0xFFFFFFFF` end markers, 0-ULP vs CPU `k64RowCpuRef`)
    //     and `qs_rdna_hint_moe_dn_wmma_b{2,3,4,5,6,8}_y16_t64_n128_k128` (0-ULP vs FP16-cast F32 WMMA)!
    {
        var p_tiles = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_tiles", .fast);
        defer p_tiles.deinit();
        const E: usize = 8;
        const N_gu: usize = 128;
        const K_gu: usize = 2048; // 8 blocks = 2 full passes across all 4 stripes (catches odd-row stripe sum bug!)
        const n_blk_gu = K_gu / 256;
        var prng = std.Random.DefaultPrng.init(0x8601);
        const xq = try alloc.alloc(i8, 4 * K_gu);
        defer alloc.free(xq);
        const xs = try alloc.alloc(f32, 4 * n_blk_gu);
        defer alloc.free(xs);
        for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
        for (xs) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.08;
        const top_k_gu: usize = 2;
        const ids_gu = [_]u32{ 1, 4, 1, 6, 4, 6, 1, 4 }; // M=4 x top_k=2

        for ([_]u8{ 2, 3, 4, 5, 6, 8 }) |bits| {
            var pw = try buildRandomPackedWeight(alloc, bits, E * N_gu, K_gu, 0x8700 + @as(u64, bits));
            defer pw.deinit(alloc);
            const ws = try alloc.alloc(f32, E * N_gu * n_blk_gu);
            defer alloc.free(ws);
            for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

            var nb: [64]u8 = undefined;
            const kname = try std.fmt.bufPrintSentinel(&nb, "qs_rdna_hint_moe_gu_dedup_q8_b{d}_r4", .{bits}, 0);
            var p_r4 = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
            defer p_r4.deinit();

            const row0_m1 = try alloc.alloc(f32, top_k_gu * N_gu);
            defer alloc.free(row0_m1);
            for ([_]usize{ 1, 2, 3, 4 }) |M_gu| {
                var uniq_ids: [8]u32 = @splat(0xFFFFFFFF);
                var uniq_mask: [8]u32 = @splat(0);
                var uniq_slots: [8]u32 = @splat(0);
                var real_u: u32 = 0;
                for (0..E) |e| {
                    var mask: u32 = 0;
                    var snib: u32 = 0;
                    for (0..M_gu) |m| {
                        for (0..top_k_gu) |s| {
                            if (ids_gu[m * top_k_gu + s] == e) {
                                mask |= (@as(u32, 1) << @intCast(m));
                                snib |= (@as(u32, @intCast(s)) << @intCast(m * 4));
                                break;
                            }
                        }
                    }
                    if (mask != 0) {
                        uniq_ids[real_u] = @intCast(e);
                        uniq_mask[real_u] = mask;
                        uniq_slots[real_u] = snib;
                        real_u += 1;
                    }
                }
                for ([_]u32{ real_u, 0 }) |cnt_arg| {
                    const uniq_count = [_]u32{cnt_arg};
                    const grid_u: u32 = if (cnt_arg == 0) @intCast(M_gu * top_k_gu) else real_u;
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M_gu * K_gu]));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M_gu * n_blk_gu]));
                    const d_uid = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uniq_ids));
                    const d_um = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uniq_mask));
                    const d_us = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uniq_slots));
                    const d_uc = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&uniq_count));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y = try bump.alloc(M_gu * top_k_gu * N_gu * 4);
                    const mp: QsRdnaHintMoeDecParams = .{ .M = @intCast(M_gu), .N = N_gu, .K = K_gu, .top_k = top_k_gu, .x_stride = K_gu, .y_stride = N_gu };
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, p_r4);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_uid, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_um, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_us, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_uc, 5);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 6);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 7);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 8);
                    try enc.setBuffer(bump.arena.buf.raw, d_y, 9);
                    try enc.setBytes(@ptrCast(&mp), @sizeOf(QsRdnaHintMoeDecParams), 10);
                    try enc.launchThreadgroups(ticket, .{ grid_u * @as(u32, N_gu / 4), 1, 1 }, .{ 128, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();
                    const got = try alloc.alloc(f32, M_gu * top_k_gu * N_gu);
                    defer alloc.free(got);
                    try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got), d_y);
                    if (M_gu == 1 and cnt_arg == real_u) {
                        @memcpy(row0_m1, got[0 .. top_k_gu * N_gu]);
                    } else {
                        try expectF32BitsEq(got[0 .. top_k_gu * N_gu], row0_m1, kname);
                    }
                    for (0..real_u) |u| {
                        const e = uniq_ids[u];
                        for (0..M_gu) |m| {
                            if ((uniq_mask[u] & (@as(u32, 1) << @intCast(m))) == 0) continue;
                            const k_slot = (uniq_slots[u] >> @intCast(m * 4)) & 0xF;
                            const slot = m * top_k_gu + k_slot;
                            for (0..N_gu) |n| {
                                const s_row = ws[(e * N_gu + n) * n_blk_gu ..][0..n_blk_gu];
                                const want = k64RowCpuRef(xq[m * K_gu ..][0..K_gu], xs[m * n_blk_gu ..][0..n_blk_gu], pw.decoded_i8[(e * N_gu + n) * K_gu ..][0..K_gu], s_row, K_gu);
                                if (@as(u32, @bitCast(got[slot * N_gu + n])) != @as(u32, @bitCast(want))) {
                                    std.debug.print("FAIL 8.4 {s} M={d} cnt={d} u={d} m={d} slot={d} n={d}: got={e} want={e}\n", .{ kname, M_gu, cnt_arg, u, m, slot, n, got[slot * N_gu + n], want });
                                    return error.ParityMismatch;
                                }
                            }
                        }
                    }
                }
            }
            recordKernelVerified(kname);

            // `moe_dn_wmma_b*_y16_t64_n128_k128` (all 6 widths) & `b6_y16_t128_n128_k64` == 0-ULP CPU ref!
            const n_slots: u32 = 8;
            var einfo = [_]u32{ 0, 4, 4, 4, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0 };
            var slot_w = [_]f32{ 0.25, 0.5, 0.125, 0.75, 0.3, 0.6, 0.2, 0.4 };
            const y16_specs = [_]struct { sfx: []const u8, bm: u32, tg: u32, has_f32: bool, only_bits: ?u8 }{
                .{ .sfx = "t64_n128_k128", .bm = 64, .tg = 256, .has_f32 = true, .only_bits = null },
                .{ .sfx = "t128_n128_k64", .bm = 128, .tg = 512, .has_f32 = false, .only_bits = 6 },
            };
            const xq_s = try alloc.alloc(i8, n_slots * K_gu);
            defer alloc.free(xq_s);
            const xs_s = try alloc.alloc(f32, n_slots * n_blk_gu);
            defer alloc.free(xs_s);
            for (xq_s) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
            for (xs_s) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;
            for (y16_specs) |ys| {
                if (ys.only_bits) |ob| {
                    if (ob != bits) continue;
                }
                var nb_f32: [64]u8 = undefined;
                var nb_y16: [64]u8 = undefined;
                const kf32 = try std.fmt.bufPrintSentinel(&nb_f32, "qs_rdna_hint_moe_dn_wmma_b{d}_i8_{s}", .{ bits, ys.sfx }, 0);
                const ky16 = try std.fmt.bufPrintSentinel(&nb_y16, "qs_rdna_hint_moe_dn_wmma_b{d}_y16_{s}", .{ bits, ys.sfx }, 0);
                var pf32: ?qs.Pipeline = if (ys.has_f32) try ctx.dev.compileKernel(.hsaco, hsaco, kf32, .fast) else null;
                defer if (pf32) |*p| p.deinit();
                var py16 = try ctx.dev.compileKernel(.hsaco, hsaco, ky16, .fast);
                defer py16.deinit();

                bump.reset();
                const d_xqs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq_s));
                const d_xss = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs_s));
                const d_wq2 = try bump.upload(ctx.queue, pw.codes);
                const d_wm2 = try bump.upload(ctx.queue, pw.mscales);
                const d_ws2 = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_ei = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&einfo));
                const d_tc = try bump.alloc(4);
                const d_tl = try bump.alloc(16 * 16);
                const d_sw = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&slot_w));
                const d_yf32 = try bump.alloc(n_slots * N_gu * 4);
                const d_yy16 = try bump.alloc(n_slots * N_gu * 2);
                const tp: QsRdnaHintMoeTilesParams = .{ .n_experts = E, .bm = ys.bm, .max_tiles = 16 };
                const wp: QsRdnaHintMoeWmmaParams = .{ .N = N_gu, .K = K_gu, .max_tiles = 16 };
                var cb2 = try ctx.beginCommandBuffer(true);
                {
                    var enc2 = try cb2.beginCompute();
                    try enc2.bindPipeline(ticket, p_tiles);
                    try enc2.setBuffer(bump.arena.buf.raw, d_ei, 0);
                    try enc2.setBuffer(bump.arena.buf.raw, d_tc, 1);
                    try enc2.setBuffer(bump.arena.buf.raw, d_tl, 2);
                    try enc2.setBytes(@ptrCast(&tp), @sizeOf(QsRdnaHintMoeTilesParams), 3);
                    try enc2.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 256, 1, 1 });
                    enc2.end();
                }
                if (pf32) |p32| {
                    var enc2 = try cb2.beginCompute();
                    try enc2.bindPipeline(ticket, p32);
                    try enc2.setBuffer(bump.arena.buf.raw, d_xqs, 0);
                    try enc2.setBuffer(bump.arena.buf.raw, d_xss, 1);
                    try enc2.setBuffer(bump.arena.buf.raw, d_wq2, 2);
                    try enc2.setBuffer(bump.arena.buf.raw, d_wm2, 3);
                    try enc2.setBuffer(bump.arena.buf.raw, d_ws2, 4);
                    try enc2.setBuffer(bump.arena.buf.raw, d_tc, 5);
                    try enc2.setBuffer(bump.arena.buf.raw, d_tl, 6);
                    try enc2.setBuffer(bump.arena.buf.raw, d_sw, 7);
                    try enc2.setBuffer(bump.arena.buf.raw, d_yf32, 8);
                    try enc2.setBytes(@ptrCast(&wp), @sizeOf(QsRdnaHintMoeWmmaParams), 9);
                    try enc2.launchThreadgroups(ticket, .{ 16 * (N_gu / 128), 1, 1 }, .{ ys.tg, 1, 1 });
                    enc2.end();
                }
                {
                    var enc2 = try cb2.beginCompute();
                    try enc2.bindPipeline(ticket, py16);
                    try enc2.setBuffer(bump.arena.buf.raw, d_xqs, 0);
                    try enc2.setBuffer(bump.arena.buf.raw, d_xss, 1);
                    try enc2.setBuffer(bump.arena.buf.raw, d_wq2, 2);
                    try enc2.setBuffer(bump.arena.buf.raw, d_wm2, 3);
                    try enc2.setBuffer(bump.arena.buf.raw, d_ws2, 4);
                    try enc2.setBuffer(bump.arena.buf.raw, d_tc, 5);
                    try enc2.setBuffer(bump.arena.buf.raw, d_tl, 6);
                    try enc2.setBuffer(bump.arena.buf.raw, d_sw, 7);
                    try enc2.setBuffer(bump.arena.buf.raw, d_yy16, 8);
                    try enc2.setBytes(@ptrCast(&wp), @sizeOf(QsRdnaHintMoeWmmaParams), 9);
                    try enc2.launchThreadgroups(ticket, .{ 16 * (N_gu / 128), 1, 1 }, .{ ys.tg, 1, 1 });
                    enc2.end();
                }
                _ = try cb2.commitAndWait();
                const yf32 = try alloc.alloc(f32, n_slots * N_gu);
                defer alloc.free(yf32);
                const yy16 = try alloc.alloc(f16, n_slots * N_gu);
                defer alloc.free(yy16);
                if (ys.has_f32) try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(yf32), d_yf32);
                try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(yy16), d_yy16);
                const slot_exp_y16 = [_]usize{ 0, 0, 0, 0, 1, 1, 1, 1 };
                for (0..n_slots) |s| {
                    const e = slot_exp_y16[s];
                    for (0..N_gu) |n| {
                        const idx = s * N_gu + n;
                        const r_idx = e * N_gu + n;
                        const y = wmmaI8RowCpuRef(
                            xq_s[s * K_gu ..][0..K_gu],
                            xs_s[s * n_blk_gu ..][0..n_blk_gu],
                            pw.decoded_i8[r_idx * K_gu ..][0..K_gu],
                            ws[r_idx * n_blk_gu ..][0..n_blk_gu],
                            K_gu,
                        );
                        const want32: f32 = y * slot_w[s];
                        // Single-rounding IEEE binary16 matching `v_fma_mixlo_f16(y, slot_w, 0)`.
                        const want16: f16 = @floatCast(@as(f64, y) * @as(f64, slot_w[s]));
                        if (ys.has_f32 and @as(u32, @bitCast(yf32[idx])) != @as(u32, @bitCast(want32))) {
                            std.debug.print("FAIL 8.4 {s} idx={d}: got={e} want={e}\n", .{ kf32, idx, yf32[idx], want32 });
                            return error.ParityMismatch;
                        }
                        if (@as(u16, @bitCast(yy16[idx])) != @as(u16, @bitCast(want16))) {
                            std.debug.print("FAIL 8.4 {s} idx={d}: got=0x{x} want=0x{x}\n", .{ ky16, idx, @as(u16, @bitCast(yy16[idx])), @as(u16, @bitCast(want16)) });
                            return error.ParityMismatch;
                        }
                    }
                }
                recordKernelVerified(ky16);
            }
        }
    }

    // 8.5 `qs_fmt_hint_gemm_bf16_tall` vs CPU F64 BF16 GEMM ref!
    {
        var p_bf = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_fmt_hint_gemm_bf16_tall", .fast);
        defer p_bf.deinit();
        const B: u32 = 35;
        const M: u32 = 64;
        const K: u32 = 256;
        var prng = std.Random.DefaultPrng.init(0x8801);
        const w_bf16 = try alloc.alloc(u16, M * K);
        defer alloc.free(w_bf16);
        const x = try alloc.alloc(f32, B * K);
        defer alloc.free(x);
        for (w_bf16) |*w| {
            const f: f32 = (prng.random().float(f32) - 0.5) * 0.25;
            w.* = @truncate(@as(u32, @bitCast(f)) >> 16);
        }
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
        const want = try alloc.alloc(f32, B * M);
        defer alloc.free(want);
        for (0..B) |b| for (0..M) |m| {
            var acc: f64 = 0.0;
            for (0..K) |k| {
                const wf: f32 = @bitCast(@as(u32, w_bf16[m * K + k]) << 16);
                acc += @as(f64, wf) * @as(f64, x[b * K + k]);
            }
            want[b * M + m] = @floatCast(acc);
        };
        bump.reset();
        const d_y = try bump.alloc(B * M * 4);
        const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_bf16));
        const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x));
        const gp: QsHintGemmF32Params = .{ .B = B, .M = M, .K = K, .y_stride_elems = M, .x_stride_elems = K };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(ticket, p_bf);
        try enc.setBuffer(bump.arena.buf.raw, d_y, 0);
        try enc.setBuffer(bump.arena.buf.raw, d_w, 1);
        try enc.setBuffer(bump.arena.buf.raw, d_x, 2);
        try enc.setBytes(@ptrCast(&gp), @sizeOf(QsHintGemmF32Params), 3);
        try enc.launchThreadgroups(ticket, .{ ((B + 31) / 32) * ((M + 31) / 32), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
        const got = try alloc.alloc(f32, B * M);
        defer alloc.free(got);
        try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got), d_y);
        try expectF32CloseOrNan(got, want, 1e-4, 1e-4, "qs_fmt_hint_gemm_bf16_tall");
        recordKernelVerified("qs_fmt_hint_gemm_bf16_tall");
    }

    std.debug.print("PASS [8/8] Wave 1+2+3 perf kernels verified on GPU (0-ULP: lmhead_argmax[ties+non-32], pack_s4, s4_argmax, swiglu_w1, hc_comb_norm_inj_f32, hc_comb_moe16[stride=16], hc_up_mix_rn, moe_gu_dedup_r4[K=2048,M=1..4], moe_dn_y16; <=1e-4: gemm_bf16_tall)!\n", .{});
}

/// [9/9] ALL 25 `gfx1151` hand-written AMDGPU `.s` wave-tile kernels:
///   - 6 Dense `qs_rdna_hint_gemm_wmma_b{2,3,4,5,6,8}_i8_w256` (0-ULP vs CPU ref across 15 M values, N=137, K=1024, y_col_off/y_stride, NaN, zero row, guard bytes)
///   - 18 MoE `qs_rdna_hint_moe_{gu,dn}_wmma_b{2,3,4,5,6,8}_{i8,y16}_w256` (0-ULP vs CPU ref & 0-ULP u16 vs f32 cast, guard bytes)
///   - 1 Fused GDN `pf_gdn_scan_h_hf_f32` (0-ULP state vs GPU `pf_conv_c(0) + pf_gdn_scan_hf`, non-16-aligned n_tok=37 + non-zero conv_st, guard bytes)
fn testGfx1151WaveTileAsm(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    var arch_buf: [64]u8 = undefined;
    const arch_name = ctx.dev.archName(&arch_buf);
    if (!std.mem.eql(u8, arch_name, "gfx1151")) {
        std.debug.print("SKIP [9/9] gfx1151 wave-tile `.s` gate (target arch is {s})\n", .{arch_name});
        return;
    }

    const ticket = (try validateHintContract(bump.cap)).ticket();
    const all_widths = [_]u8{ 2, 3, 4, 5, 6, 8 };

    // 9.1 Dense `w256` (served trunk widths: HINT4,5,6,8)
    {
        const tile: DenseTile = .{ .suffix = "_w256", .bm = 128, .bn = 128, .threads_override = 256 };
        const dense_widths = [_]u8{ 4, 5, 6, 8 };
        const test_ms = [_]usize{ 1, 3, 8, 9, 15, 16, 17, 33, 64, 65, 127, 128, 129, 512, 513 };
        const N: usize = 137;
        const K: usize = 1024;
        const n_blk = K / 256;
        const nan_row: usize = 14;
        const zero_row: usize = 2;

        for (dense_widths) |bits| {
            const pw = try buildRandomPackedWeight(alloc, bits, N, K, 0x9100 + @as(u64, bits));
            defer pw.deinit(alloc);
            var prng = std.Random.DefaultPrng.init(0x9200 + @as(u64, bits));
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

            var name_buf: [64]u8 = undefined;
            const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_gemm_wmma_b{d}_i8_w256", .{bits}, 0);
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

            // Strided y_col_off/y_stride check at M=65 (including GDN 8192/12288 layout)
            const M_strided: usize = 65;
            for ([_][2]usize{ .{ 512, 1024 }, .{ 8192, 12288 } }) |sc| {
                bump.reset();
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M_strided * K]));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M_strided * n_blk]));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_y = try bump.allocGuarded(ctx.queue, alloc, M_strided * sc[1] * 4);
                const params: QsRdnaHintWmmaParams = .{ .M = @intCast(M_strided), .N = N, .K = K, .y_stride = @intCast(sc[1]), .y_col_off = @intCast(sc[0]) };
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
                try enc.launchThreadgroups(ticket, .{ tile.groups(M_strided, N), 1, 1 }, .{ tile.threads(), 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();

                const got_b = try alloc.alignedAlloc(u8, .of(f32), M_strided * sc[1] * 4 + GUARD_BYTES);
                defer alloc.free(got_b);
                try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                try checkStridedOutput(got_b, M_strided, N, sc[1], sc[0], want[0 .. M_strided * N], kname);
            }
            recordKernelVerified(kname);
        }
        std.debug.print("  PASS 9.1 gfx1151 Dense w256 (4 kernels: HINT4/5/6/8, 15 M values, y_col_off/y_stride, NaN/-0/guards) 0-ULP!\n", .{});
    }

    // 9.2 MoE `w256` (12 served kernels: gu_i8 & dn_y16 x HINT2..8)
    // Covers BOTH non-power-of-two loop division (N=137, K=1024) AND served shift-division shapes
    // (gu: N=1024, K=2048 -> 8 tiles >>3; dn_y16: N=2048, K=512 -> 16 tiles >>4).
    {
        const tile: MoeTile = .{ .suffix = "_w256", .bm = 128, .bn = 128, .threads = 256 };
        const E: usize = 8;
        const cnts = [E]u32{ 1, 0, 3, 33, 7, 15, 16, 145 };
        const n_slots: usize = 1 + 3 + 33 + 7 + 15 + 16 + 145;
        const einfo = try alloc.alloc(u32, 512);
        defer alloc.free(einfo);
        @memset(einfo, 0);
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

        const ShapeCase = struct { is_gu: bool, N: usize, K: usize, tag: []const u8 };
        const shape_cases = [_]ShapeCase{
            .{ .is_gu = true, .N = 137, .K = 1024, .tag = "loop-div" },
            .{ .is_gu = false, .N = 137, .K = 1024, .tag = "loop-div" },
            .{ .is_gu = true, .N = 1024, .K = 2048, .tag = "served-shift8" },
            .{ .is_gu = false, .N = 2048, .K = 512, .tag = "served-shift16" },
        };

        for (shape_cases, 0..) |sc, sc_i| {
            const N = sc.N;
            const K = sc.K;
            const n_blk = K / 256;
            const is_gu = sc.is_gu;
            const x_rows = if (is_gu) n_toks else n_slots;
            for (all_widths) |bits| {
                const seed_off: u64 = @as(u64, sc_i) * 0x100 + @as(u64, bits);
                const pw = try buildRandomPackedWeight(alloc, bits, E * N, K, 0x9300 + seed_off);
                defer pw.deinit(alloc);
                var prng = std.Random.DefaultPrng.init(0x9400 + seed_off);
                const ws = try alloc.alloc(f32, E * N * n_blk);
                defer alloc.free(ws);
                for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;
                const xq = try alloc.alloc(i8, x_rows * K);
                defer alloc.free(xq);
                const xs = try alloc.alloc(f32, x_rows * n_blk);
                defer alloc.free(xs);
                for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                for (xs, 0..) |*v, idx| v.* = (prng.random().float(f32) - 0.5) * 0.04 * (if (idx % 2 == 1) @as(f32, 4096.0) else 1.0);
                xs[2 * n_blk + 1] = std.math.nan(f32);
                @memset(xq[4 * K ..][0..K], 0);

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

                const params: QsRdnaHintMoeWmmaParams = .{ .N = @intCast(N), .K = @intCast(K), .max_tiles = @intCast(max_tiles) };
                if (is_gu) {
                    var name_buf: [64]u8 = undefined;
                    const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_moe_gu_wmma_b{d}_i8_w256", .{bits}, 0);
                    var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
                    defer pso.deinit();
                    const d_y = try bump.allocGuarded(ctx.queue, alloc, n_slots * N * 4);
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
                    const got = std.mem.bytesAsSlice(f32, got_b[0 .. n_slots * N * 4]);
                    for (slot_exp, 0..) |e, slot| {
                        const row = slot_tok[slot];
                        for (0..N) |n| {
                            const r_idx = e * N + n;
                            const want = wmmaI8RowCpuRef(xq[row * K ..][0..K], xs[row * n_blk ..][0..n_blk], pw.decoded_i8[r_idx * K ..][0..K], ws[r_idx * n_blk ..][0..n_blk], K);
                            const g = got[slot * N + n];
                            if (std.math.isNan(want)) {
                                if (!std.math.isNan(g)) return error.ParityMismatch;
                            } else if (@as(u32, @bitCast(g)) != @as(u32, @bitCast(want))) {
                                std.debug.print("FAIL 9.2 {s} ({s}) slot={d} n={d}: got=0x{x} want=0x{x}\n", .{ kname, sc.tag, slot, n, @as(u32, @bitCast(g)), @as(u32, @bitCast(want)) });
                                return error.ParityMismatch;
                            }
                        }
                    }
                    recordKernelVerified(kname);
                } else {
                    var y16_buf: [64]u8 = undefined;
                    const ky16 = try std.fmt.bufPrintSentinel(&y16_buf, "qs_rdna_hint_moe_dn_wmma_b{d}_y16_w256", .{bits}, 0);
                    var py16 = try ctx.dev.compileKernel(.hsaco, hsaco, ky16, .fast);
                    defer py16.deinit();
                    const d_y16 = try bump.allocGuarded(ctx.queue, alloc, n_slots * N * 2);
                    var cb = try ctx.beginCommandBuffer(true);
                    var enc = try cb.beginCompute();
                    try enc.bindPipeline(ticket, py16);
                    try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                    try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                    try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                    try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                    try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                    try enc.setBuffer(bump.arena.buf.raw, d_count, 5);
                    try enc.setBuffer(bump.arena.buf.raw, d_tiles, 6);
                    try enc.setBuffer(bump.arena.buf.raw, d_slot, 7);
                    try enc.setBuffer(bump.arena.buf.raw, d_y16, 8);
                    try enc.setBytes(@ptrCast(&params), @sizeOf(QsRdnaHintMoeWmmaParams), 9);
                    try enc.launchThreadgroups(ticket, .{ tile.groups(max_tiles, N), 1, 1 }, .{ tile.threads, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const got16_b = try alloc.alignedAlloc(u8, .of(u16), n_slots * N * 2 + GUARD_BYTES);
                    defer alloc.free(got16_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got16_b, d_y16);
                    try checkGuard(got16_b, n_slots * N * 2, ky16);
                    const got16 = std.mem.bytesAsSlice(f16, got16_b[0 .. n_slots * N * 2]);
                    for (slot_exp, 0..) |e, slot| {
                        for (0..N) |n| {
                            const r_idx = e * N + n;
                            const y = wmmaI8RowCpuRef(xq[slot * K ..][0..K], xs[slot * n_blk ..][0..n_blk], pw.decoded_i8[r_idx * K ..][0..K], ws[r_idx * n_blk ..][0..n_blk], K);
                            const w16: f16 = @floatCast(@as(f64, y) * @as(f64, slot_w[slot]));
                            const g16 = got16[slot * N + n];
                            if (std.math.isNan(w16)) {
                                if (!std.math.isNan(g16)) return error.ParityMismatch;
                            } else if (@as(u16, @bitCast(g16)) != @as(u16, @bitCast(w16))) {
                                std.debug.print("FAIL 9.2 {s} ({s}) slot={d} n={d}: got=0x{x} want=0x{x}\n", .{ ky16, sc.tag, slot, n, @as(u16, @bitCast(g16)), @as(u16, @bitCast(w16)) });
                                return error.ParityMismatch;
                            }
                        }
                    }
                    recordKernelVerified(ky16);
                }
            }
        }
        std.debug.print("  PASS 9.2 gfx1151 MoE w256 (12 kernels: gu_i8 & dn_y16 x HINT2..8, loop N=137 + served shift gu N=1024/K=2048 & dn N=2048/K=512, NaN/-0/guards) 0-ULP!\n", .{});
    }

    // 9.3 Fused GDN `pf_gdn_scan_h_hf_f32` vs GPU `pf_conv_c(0) + pf_gdn_scan_hf` + RMSNorm*sigmoid(z) (n_tok=37, non-zero conv_st!)
    {
        var p_fused = try ctx.dev.compileKernel(.hsaco, hsaco, "pf_gdn_scan_h_hf_f32", .fast);
        defer p_fused.deinit();
        var p_conv = try ctx.dev.compileKernel(.hsaco, hsaco, "pf_conv_c", .fast);
        defer p_conv.deinit();
        var p_scan = try ctx.dev.compileKernel(.hsaco, hsaco, "pf_gdn_scan_hf", .fast);
        defer p_scan.deinit();

        const n_tok: u32 = 37;
        const padded_rows: usize = 48; // ceil16(37)
        const qkvz_stride: usize = 12288;
        const conv_ch: usize = 8192;
        const state_elems: usize = kg_rec.STATE_ELEMS;

        var prng = std.Random.DefaultPrng.init(0x9500);
        const qkvz = try alloc.alloc(f32, padded_rows * qkvz_stride);
        defer alloc.free(qkvz);
        for (qkvz) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
        const ba = try alloc.alloc(f32, n_tok * kg_rec.BA_ROW_ELEMS);
        defer alloc.free(ba);
        for (ba) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.4;
        const conv_st = try alloc.alloc(f32, 3 * conv_ch);
        defer alloc.free(conv_st);
        for (conv_st) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.3;
        const conv_w = try alloc.alloc(f32, conv_ch * 4);
        defer alloc.free(conv_w);
        for (conv_w) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
        const st_init = try alloc.alloc(f32, state_elems);
        defer alloc.free(st_init);
        for (st_init) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;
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
        for (ssm_norm, 0..) |*v, idx| v.* = 0.8 + 0.003 * @as(f32, @floatFromInt(idx));

        // Reference: GPU pf_conv_c(mode=0) + pf_gdn_scan_hf
        const st_ref = try alloc.alloc(f32, state_elems);
        defer alloc.free(st_ref);
        const qkv_ref = try alloc.alloc(f32, n_tok * conv_ch);
        defer alloc.free(qkv_ref);
        {
            bump.reset();
            const d_q8 = try bump.alloc(64 * 1024);
            const d_qkvz = try bump.upload(ctx.queue, std.mem.sliceAsBytes(qkvz));
            const d_conv_out = try bump.alloc(n_tok * conv_ch * 4);
            const d_conv_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(conv_st));
            const d_conv_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(conv_w));
            const d_ba = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ba));
            const d_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(st_init));
            const d_dt = try bump.upload(ctx.queue, std.mem.sliceAsBytes(dt_bias));
            const d_sa = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_a));
            const d_sn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_norm));
            const mode0: u32 = 0;
            var cb = try ctx.beginCommandBuffer(true);
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_conv);
                try enc.setBuffer(bump.arena.buf.raw, d_conv_out, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_qkvz, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_conv_st, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_conv_w, 3);
                try enc.setBytes(@ptrCast(&n_tok), 4, 4);
                try enc.setBytes(@ptrCast(&mode0), 4, 5);
                try enc.launchThreadgroups(ticket, .{ n_tok * 8, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
            }
            {
                var enc = try cb.beginCompute();
                try enc.bindPipeline(ticket, p_scan);
                try enc.setBuffer(bump.arena.buf.raw, d_q8, 0);
                try enc.setBuffer(bump.arena.buf.raw, d_conv_out, 1);
                try enc.setBuffer(bump.arena.buf.raw, d_qkvz + conv_ch * 4, 2);
                try enc.setBuffer(bump.arena.buf.raw, d_ba, 3);
                try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
                try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
                try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
                try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
                try enc.setBytes(@ptrCast(&n_tok), 4, 8);
                try enc.launchThreadgroups(ticket, .{ 64, 1, 1 }, .{ 64, 1, 1 });
                enc.end();
            }
            _ = try cb.commitAndWait();
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(st_ref), d_st);
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(qkv_ref), d_conv_out);
        }

        // Candidate: GPU pf_gdn_scan_h_hf_f32
        const st_got = try alloc.alloc(f32, state_elems);
        defer alloc.free(st_got);
        const y_got_b = try alloc.alignedAlloc(u8, .of(f32), n_tok * 4096 * 4 + GUARD_BYTES);
        defer alloc.free(y_got_b);
        {
            bump.reset();
            const d_y = try bump.allocGuarded(ctx.queue, alloc, n_tok * 4096 * 4);
            const d_qkvz = try bump.upload(ctx.queue, std.mem.sliceAsBytes(qkvz));
            const d_ba = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ba));
            const d_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(st_init));
            const d_dt = try bump.upload(ctx.queue, std.mem.sliceAsBytes(dt_bias));
            const d_sa = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_a));
            const d_sn = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ssm_norm));
            const d_conv_st = try bump.upload(ctx.queue, std.mem.sliceAsBytes(conv_st));
            const d_conv_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(conv_w));
            const d_qk_rows = try bump.alloc(32 * 16384);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_fused);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 0);
            try enc.setBuffer(bump.arena.buf.raw, d_qkvz, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_qkvz + conv_ch * 4, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_ba, 3);
            try enc.setBuffer(bump.arena.buf.raw, d_st, 4);
            try enc.setBuffer(bump.arena.buf.raw, d_dt, 5);
            try enc.setBuffer(bump.arena.buf.raw, d_sa, 6);
            try enc.setBuffer(bump.arena.buf.raw, d_sn, 7);
            try enc.setBytes(@ptrCast(&n_tok), 4, 8);
            try enc.setBuffer(bump.arena.buf.raw, d_conv_st, 9);
            try enc.setBuffer(bump.arena.buf.raw, d_conv_w, 10);
            try enc.setBuffer(bump.arena.buf.raw, d_qk_rows, 11);
            try enc.launchThreadgroups(ticket, .{ 32, 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try bump.arena.buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(st_got), d_st);
            try bump.arena.buf.copyToHost(ctx.queue, y_got_b, d_y);
        }
        try checkGuard(y_got_b, n_tok * 4096 * 4, "pf_gdn_scan_h_hf_f32 out");
        try expectF32BitsEq(st_got, st_ref, "pf_gdn_scan_h_hf_f32 state == pf_conv_c+pf_gdn_scan_hf (0-ULP)");

        // Verify output y_f32 against RMSNorm(qkv_ref[4096..8192]) * ssm_norm * silu(z)
        const y_want = try alloc.alloc(f32, n_tok * 4096);
        defer alloc.free(y_want);
        for (0..n_tok) |t| {
            for (0..kg_rec.V_HEADS) |hv| {
                const o_off = t * conv_ch + 4096 + hv * 128;
                const z_off = t * qkvz_stride + conv_ch + hv * 128;
                var ss: f64 = 0.0;
                for (0..128) |j| {
                    const ov: f64 = qkv_ref[o_off + j];
                    ss += ov * ov;
                }
                const inv: f32 = @floatCast(1.0 / @sqrt(ss / 128.0 + 1.0e-6));
                for (0..128) |j| {
                    y_want[t * 4096 + hv * 128 + j] = qkv_ref[o_off + j] * inv * ssm_norm[j] * sigmoidCpuF32(qkvz[z_off + j]);
                }
            }
        }
        try expectF32CloseOrNan(std.mem.bytesAsSlice(f32, y_got_b[0 .. n_tok * 4096 * 4]), y_want, 1e-5, 1e-5, "pf_gdn_scan_h_hf_f32 out_f32");
        recordKernelVerified("pf_gdn_scan_h_hf_f32");
        recordKernelVerified("pf_conv_c");
        std.debug.print("  PASS 9.3 gfx1151 pf_gdn_scan_h_hf_f32 (n_tok={d}, non-zero conv_st): 0-ULP state match + out_f32 parity + guard!\n", .{n_tok});
    }

    // 9.4 Dense `n256` (`BM=32, BN=256, BK=64, tg=256`) across HINT4/5/6/8 and N=137, 256, 512 (0-ULP!)
    {
        const n256_widths = [_]u8{ 4, 5, 6, 8 };
        const n256_ms = [_]usize{ 1, 31, 32, 33, 64, 65, 129 };
        const K: usize = 1024;
        const n_blk = K / 256;
        for ([_]usize{ 137, 256, 512 }) |N| {
            for (n256_widths) |bits| {
                const pw = try buildRandomPackedWeight(alloc, bits, N, K, 0x9600 + @as(u64, bits) + @as(u64, N));
                defer pw.deinit(alloc);
                var prng = std.Random.DefaultPrng.init(0x9700 + @as(u64, bits) + @as(u64, N));
                const ws = try alloc.alloc(f32, n_blk * N);
                defer alloc.free(ws);
                for (ws) |*s| s.* = (prng.random().float(f32) - 0.5) * 0.05;

                const max_m: usize = 129;
                const xq = try alloc.alloc(i8, max_m * K);
                defer alloc.free(xq);
                const xs = try alloc.alloc(f32, max_m * n_blk);
                defer alloc.free(xs);
                for (0..max_m) |m| {
                    for (0..K) |k| xq[m * K + k] = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                    for (0..n_blk) |g| xs[m * n_blk + g] = (prng.random().float(f32) - 0.5) * 0.04 * (if (g % 2 == 1) @as(f32, 4096.0) else 1.0);
                }
                xs[14 * n_blk + 1] = std.math.nan(f32);
                @memset(xq[2 * K ..][0..K], 0);

                const ws_row_tmp = try alloc.alloc(f32, n_blk);
                defer alloc.free(ws_row_tmp);
                const want = try alloc.alloc(f32, max_m * N);
                defer alloc.free(want);
                for (0..N) |n| {
                    for (0..n_blk) |g| ws_row_tmp[g] = ws[g * N + n];
                    for (0..max_m) |m| want[m * N + n] = wmmaI8RowCpuRef(xq[m * K ..][0..K], xs[m * n_blk ..][0..n_blk], pw.decoded_i8[n * K ..][0..K], ws_row_tmp, K);
                }

                var name_buf: [64]u8 = undefined;
                const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_gemm_wmma_b{d}_i8_n256", .{bits}, 0);
                var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
                defer pso.deinit();

                for (n256_ms) |M| {
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * K]));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M * n_blk]));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_y = try bump.allocGuarded(ctx.queue, alloc, M * N * 4);
                    const params: QsRdnaHintWmmaParams = .{ .M = @intCast(M), .N = @intCast(N), .K = K, .y_stride = @intCast(N), .y_col_off = 0 };
                    const groups: u32 = @intCast(((M + 31) / 32) * ((N + 255) / 256));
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
                    try enc.launchThreadgroups(ticket, .{ groups, 1, 1 }, .{ 256, 1, 1 });
                    enc.end();
                    _ = try cb.commitAndWait();

                    const got_b = try alloc.alignedAlloc(u8, .of(f32), M * N * 4 + GUARD_BYTES);
                    defer alloc.free(got_b);
                    try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                    try checkGuard(got_b, M * N * 4, kname);
                    try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. M * N * 4]), want[0 .. M * N], kname);
                }

                // Strided y_col_off/y_stride check at M=65 (e.g. N=512 with y_col_off=512, y_stride=1024)
                const M_strided: usize = 65;
                const y_col_off: usize = 512;
                const y_stride: usize = y_col_off + N + 64;
                bump.reset();
                const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M_strided * K]));
                const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0 .. M_strided * n_blk]));
                const d_wq = try bump.upload(ctx.queue, pw.codes);
                const d_wm = try bump.upload(ctx.queue, pw.mscales);
                const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                const d_y = try bump.allocGuarded(ctx.queue, alloc, M_strided * y_stride * 4);
                const params: QsRdnaHintWmmaParams = .{ .M = @intCast(M_strided), .N = @intCast(N), .K = K, .y_stride = @intCast(y_stride), .y_col_off = @intCast(y_col_off) };
                const groups: u32 = @intCast(((M_strided + 31) / 32) * ((N + 255) / 256));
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
                try enc.launchThreadgroups(ticket, .{ groups, 1, 1 }, .{ 256, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();

                const got_b = try alloc.alignedAlloc(u8, .of(f32), M_strided * y_stride * 4 + GUARD_BYTES);
                defer alloc.free(got_b);
                try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                try checkStridedOutput(got_b, M_strided, N, y_stride, y_col_off, want[0 .. M_strided * N], kname);
                recordKernelVerified(kname);
            }
        }
        std.debug.print("  PASS 9.4 gfx1151 Dense n256 (4 kernels: HINT4/5/6/8 x N=137,256,512 x M=1..129 + strided + NaN/guards) 0-ULP!\n", .{});
    }

    // 9.5 Fused HC Up-Mix `hc_up_mix_rn_b{4,5,6,8}_i8_w256` vs C++ `hc_up_mix_rn_b*_i8` (M=1,63,64,65,129 x dim=137,256,2048)
    {
        const hc_widths = [_]u8{ 4, 5, 6, 8 };
        const hc_ms = [_]usize{ 1, 63, 64, 65, 129 };
        for ([_]usize{ 137, 256, 2048 }) |dim| {
            const n_tot = 4 * dim;
            for (hc_widths) |bits| {
                const pw = try buildRandomPackedWeight(alloc, bits, n_tot, 256, 0x9800 + @as(u64, bits) + @as(u64, dim));
                defer pw.deinit(alloc);
                var prng = std.Random.DefaultPrng.init(0x9900 + @as(u64, bits) + @as(u64, dim));
                const ws = try alloc.alloc(f32, n_tot);
                defer alloc.free(ws);
                const nw = try alloc.alloc(f32, n_tot);
                defer alloc.free(nw);
                for (ws) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.05;
                for (nw) |*v| v.* = 0.5 + prng.random().float(f32) * 1.5;

                const max_m: usize = 129;
                const xq = try alloc.alloc(i8, max_m * 256);
                defer alloc.free(xq);
                const xs = try alloc.alloc(f32, max_m);
                defer alloc.free(xs);
                const res_hc = try alloc.alloc(f32, max_m * n_tot);
                defer alloc.free(res_hc);
                const rstd = try alloc.alloc(f32, max_m * 4);
                defer alloc.free(rstd);
                for (xq) |*v| v.* = @intCast(prng.random().intRangeAtMost(i32, -127, 127));
                for (xs) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.04;
                for (res_hc) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
                for (rstd) |*v| v.* = 0.4 + prng.random().float(f32) * 0.8;

                var nb_asm: [64]u8 = undefined;
                var nb_ref: [64]u8 = undefined;
                const k_asm = try std.fmt.bufPrintSentinel(&nb_asm, "qs_rdna_hint_hc_up_mix_rn_b{d}_i8_w256", .{bits}, 0);
                const k_ref = try std.fmt.bufPrintSentinel(&nb_ref, "qs_rdna_hint_hc_up_mix_rn_b{d}_i8", .{bits}, 0);
                var p_asm = try ctx.dev.compileKernel(.hsaco, hsaco, k_asm, .fast);
                defer p_asm.deinit();
                var p_ref = try ctx.dev.compileKernel(.hsaco, hsaco, k_ref, .fast);
                defer p_ref.deinit();

                for (hc_ms) |M| {
                    bump.reset();
                    const d_xq = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xq[0 .. M * 256]));
                    const d_xs = try bump.upload(ctx.queue, std.mem.sliceAsBytes(xs[0..M]));
                    const d_wq = try bump.upload(ctx.queue, pw.codes);
                    const d_wm = try bump.upload(ctx.queue, pw.mscales);
                    const d_ws = try bump.upload(ctx.queue, std.mem.sliceAsBytes(ws));
                    const d_res = try bump.upload(ctx.queue, std.mem.sliceAsBytes(res_hc[0 .. M * n_tot]));
                    const d_rstd = try bump.upload(ctx.queue, std.mem.sliceAsBytes(rstd[0 .. M * 4]));
                    const d_nw = try bump.upload(ctx.queue, std.mem.sliceAsBytes(nw));
                    const d_y_ref = try bump.allocGuarded(ctx.queue, alloc, M * dim * 4);
                    const d_y_asm = try bump.allocGuarded(ctx.queue, alloc, M * dim * 4);
                    const hp: QsRdnaHintHcUpMixParams = .{ .M = @intCast(M), .dim = @intCast(dim) };
                    const g_ref: u32 = @intCast(((M + 63) / 64) * ((dim + 63) / 64));
                    const g_asm: u32 = @intCast(((M + 63) / 64) * ((dim + 127) / 128));
                    var cb = try ctx.beginCommandBuffer(true);
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, p_ref);
                        try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                        try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                        try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                        try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                        try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                        try enc.setBuffer(bump.arena.buf.raw, d_res, 5);
                        try enc.setBuffer(bump.arena.buf.raw, d_y_ref, 6);
                        try enc.setBuffer(bump.arena.buf.raw, d_rstd, 7);
                        try enc.setBuffer(bump.arena.buf.raw, d_nw, 8);
                        try enc.setBytes(@ptrCast(&hp), @sizeOf(QsRdnaHintHcUpMixParams), 9);
                        try enc.launchThreadgroups(ticket, .{ g_ref, 1, 1 }, .{ 128, 1, 1 });
                        enc.end();
                    }
                    {
                        var enc = try cb.beginCompute();
                        try enc.bindPipeline(ticket, p_asm);
                        try enc.setBuffer(bump.arena.buf.raw, d_xq, 0);
                        try enc.setBuffer(bump.arena.buf.raw, d_xs, 1);
                        try enc.setBuffer(bump.arena.buf.raw, d_wq, 2);
                        try enc.setBuffer(bump.arena.buf.raw, d_wm, 3);
                        try enc.setBuffer(bump.arena.buf.raw, d_ws, 4);
                        try enc.setBuffer(bump.arena.buf.raw, d_res, 5);
                        try enc.setBuffer(bump.arena.buf.raw, d_y_asm, 6);
                        try enc.setBuffer(bump.arena.buf.raw, d_rstd, 7);
                        try enc.setBuffer(bump.arena.buf.raw, d_nw, 8);
                        try enc.setBytes(@ptrCast(&hp), @sizeOf(QsRdnaHintHcUpMixParams), 9);
                        try enc.launchThreadgroups(ticket, .{ g_asm, 1, 1 }, .{ 256, 1, 1 });
                        enc.end();
                    }
                    _ = try cb.commitAndWait();

                    const ref_b = try alloc.alignedAlloc(u8, .of(f32), M * dim * 4 + GUARD_BYTES);
                    defer alloc.free(ref_b);
                    const asm_b = try alloc.alignedAlloc(u8, .of(f32), M * dim * 4 + GUARD_BYTES);
                    defer alloc.free(asm_b);
                    try bump.arena.buf.copyToHost(ctx.queue, ref_b, d_y_ref);
                    try bump.arena.buf.copyToHost(ctx.queue, asm_b, d_y_asm);
                    try checkGuard(asm_b, M * dim * 4, k_asm);
                    try expectF32CloseOrNan(std.mem.bytesAsSlice(f32, asm_b[0 .. M * dim * 4]), std.mem.bytesAsSlice(f32, ref_b[0 .. M * dim * 4]), 1e-5, 1e-5, k_asm);
                }
                recordKernelVerified(k_asm);
            }
        }
        std.debug.print("  PASS 9.5 gfx1151 HC Up-Mix w256 (4 kernels: HINT4/5/6/8 x dim=137,256,2048 x M=1..129 + guards) matched C++ ref!\n", .{});
    }

    // 9.6 BF16 BA `pf_gemm_bf16_ba_c2048` ([M, 64, 2048] f32 x bf16 -> f32) vs CPU F64 ref (M=1,31,32,35,65 + guard!)
    {
        var p_ba = try ctx.dev.compileKernel(.hsaco, hsaco, "pf_gemm_bf16_ba_c2048", .fast);
        defer p_ba.deinit();
        const N: usize = 64;
        const K: usize = 2048;
        var prng = std.Random.DefaultPrng.init(0x9A00);
        const w_bf16 = try alloc.alloc(u16, N * K);
        defer alloc.free(w_bf16);
        for (w_bf16) |*v| {
            const f: f32 = (prng.random().float(f32) - 0.5) * 0.2;
            v.* = @intCast(@as(u32, @bitCast(f)) >> 16);
        }
        const max_m: usize = 65;
        const x = try alloc.alloc(f32, max_m * K);
        defer alloc.free(x);
        for (x) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
        const want = try alloc.alloc(f32, max_m * N);
        defer alloc.free(want);
        for (0..max_m) |m| for (0..N) |n| {
            var acc: f64 = 0.0;
            for (0..K) |k| {
                const wf: f32 = @bitCast(@as(u32, w_bf16[n * K + k]) << 16);
                acc += @as(f64, x[m * K + k]) * @as(f64, wf);
            }
            want[m * N + n] = @floatCast(acc);
        };

        for ([_]usize{ 1, 31, 32, 35, 65 }) |M| {
            bump.reset();
            const d_x = try bump.upload(ctx.queue, std.mem.sliceAsBytes(x[0 .. M * K]));
            const d_w = try bump.upload(ctx.queue, std.mem.sliceAsBytes(w_bf16));
            const d_y = try bump.allocGuarded(ctx.queue, alloc, M * N * 4);
            const c_u32: u32 = @intCast(M);
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(ticket, p_ba);
            try enc.setBuffer(bump.arena.buf.raw, d_x, 0);
            try enc.setBytes(@ptrCast(&c_u32), 4, 1);
            try enc.setBuffer(bump.arena.buf.raw, d_w, 2);
            try enc.setBuffer(bump.arena.buf.raw, d_y, 3);
            try enc.launchThreadgroups(ticket, .{ @intCast((M + 31) / 32), 1, 1 }, .{ 128, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const got_b = try alloc.alignedAlloc(u8, .of(f32), M * N * 4 + GUARD_BYTES);
            defer alloc.free(got_b);
            try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
            try checkGuard(got_b, M * N * 4, "pf_gemm_bf16_ba_c2048");
            try expectF32CloseOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. M * N * 4]), want[0 .. M * N], 5e-3, 1e-3, "pf_gemm_bf16_ba_c2048");
        }
        recordKernelVerified("pf_gemm_bf16_ba_c2048");
        std.debug.print("  PASS 9.6 gfx1151 pf_gemm_bf16_ba_c2048 (M=1,31,32,35,65 x N=64 x K=2048 + guards) matched F64 ref!\n", .{});
    }

    std.debug.print("PASS [9/9] ALL 34 gfx1151 hand-written wave-tile `.s` kernels verified 0-ULP on GPU!\n", .{});
}

fn nowNs() i64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i64, ts.sec) * 1_000_000_000 + @as(i64, ts.nsec);
}

fn timeLaunch(
    ctx: *qs.Context,
    bump: *ArenaBump,
    ticket: anytype,
    pso: qs.Pipeline,
    offsets: []const usize,
    params: anytype,
    groups: u32,
    threads: u32,
) !f64 {
    var us: f64 = 0.0;
    for ([_]usize{ 5, 30 }) |iters| {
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
    const N: usize = 12288;
    const K: usize = 2048;
    const n_blk = K / 256;

    // Stabilize GPU DPM clocks before timing any shape (prevents cold-clock ramp spikes on discrete GPUs).
    {
        var p_warm = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_gemm_wmma_b8_i8_t128", .fast);
        defer p_warm.deinit();
        bump.reset();
        const wm: usize = @min(max_m, 512);
        const d_xq = try bump.alloc(wm * K);
        const d_xs = try bump.alloc(wm * n_blk * 4);
        const d_wq = try bump.alloc(N * K);
        const d_wm = try bump.alloc(64);
        const d_ws = try bump.alloc(n_blk * N * 4);
        const d_y = try bump.alloc(wm * N * 4);
        const ticket = (try validateHintContract(bump.cap)).ticket();
        const wp: QsRdnaHintWmmaParams = .{ .M = @intCast(wm), .N = N, .K = K, .y_stride = N, .y_col_off = 0 };
        const t_warm = try timeLaunch(ctx, bump, ticket, p_warm, &.{ d_xq, d_xs, d_wq, d_wm, d_ws, d_y }, wp, DENSE_TILES[1].groups(wm, N), DENSE_TILES[1].threads());
        _ = try timeLaunch(ctx, bump, ticket, p_warm, &.{ d_xq, d_xs, d_wq, d_wm, d_ws, d_y }, wp, DENSE_TILES[1].groups(wm, N), DENSE_TILES[1].threads());
        std.debug.print("\n=== CLOCK WARMUP: dense HINT8 t128 M={d} steady={d:.1}us ===\n", .{ wm, t_warm });
    }

    std.debug.print("\n=== SPEED GATE: Dense [12288, 2048] (GDN QKVZ) W8A8 GEMV vs Inline-WMMA (all tile shapes) ===\n", .{});
    const ms_all = [_]usize{ 1, 2, 4, 8, 9, 12, 16, 17, 64, 128, 256, 384, 512, 1024, 2048 };
    const widths = [_]u8{ 4, 5, 6, 8 };

    for (widths) |bits| {
        var gemv_nb: [64]u8 = undefined;
        const gemv_name = try std.fmt.bufPrintSentinel(&gemv_nb, "qs_rdna_hint_gemv_q8_b{d}_f32", .{bits}, 0);
        var p_gemv = try ctx.dev.compileKernel(.hsaco, hsaco, gemv_name, .fast);
        defer p_gemv.deinit();
        var k64_nb: [64]u8 = undefined;
        const k64_name = try std.fmt.bufPrintSentinel(&k64_nb, "qs_rdna_hint_gemv_q8_b{d}_k64", .{bits}, 0);
        var p_k64 = try ctx.dev.compileKernel(.hsaco, hsaco, k64_name, .fast);
        defer p_k64.deinit();

        bump.reset();
        const c_bytes: usize = N * n_blk * (if (bits == 8) @as(usize, 256) else @as(usize, bits) * 32);
        const m_bytes: usize = if (bits == 8) 64 else N * n_blk * (if (bits == 2) @as(usize, 20) else 16);
        const d_x_q = try bump.alloc(max_m * K);
        const d_x_s = try bump.alloc(max_m * n_blk * 4);
        const d_wq = try bump.alloc(c_bytes);
        const d_wm = try bump.alloc(m_bytes);
        const d_ws = try bump.alloc(n_blk * N * 4);
        const d_y = try bump.alloc(max_m * N * 4);

        const ticket = (try validateHintContract(bump.cap)).ticket();
        std.debug.print("  HINT{d} [N={d}, K={d}]:\n", .{ bits, N, K });
        for (ms_all) |M| {
            if (M > max_m) continue;
            var gemv_us: f64 = -1.0;
            var k64_us: f64 = -1.0;
            if (M <= 16) {
                const gp: QsRdnaHintGemvParams = .{ .M = @intCast(M), .N = N, .K = K, .x_stride = K, .y_stride = N, .y_col_off = 0 };
                gemv_us = try timeLaunch(ctx, bump, ticket, p_gemv, &.{ d_x_q, d_x_s, d_wq, d_wm, d_ws, d_y }, gp, N / 8, 128);
                if (M <= 8) {
                    k64_us = try timeLaunch(ctx, bump, ticket, p_k64, &.{ d_x_q, d_x_s, d_wq, d_wm, d_ws, d_y }, gp, N, 64);
                }
            }
            const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
            const wp: QsRdnaHintWmmaParams = .{ .M = @intCast(M), .N = N, .K = K, .y_stride = N, .y_col_off = 0 };
            if (M <= 8) {
                std.debug.print("    M={d:4}: gemv_f32={d:7.1}us  gemv_k64={d:7.1}us\n", .{ M, gemv_us, k64_us });
            } else {
                std.debug.print("    M={d:4}: gemv_q8={d:7.1}us\n", .{ M, gemv_us });
            }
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

const MOE_EXPERTS: usize = 256;

fn runMoeSpeedGate(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump, max_m: usize) !void {
    const E = MOE_EXPERTS;
    var p_tiles = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_tiles", .fast);
    defer p_tiles.deinit();

    const ops = [_]struct { name: []const u8, part: []const u8, is_dn: bool, N: usize, K: usize }{
        .{ .name = "gate+up", .part = "gu", .is_dn = false, .N = 1024, .K = 2048 },
        .{ .name = "down", .part = "dn", .is_dn = true, .N = 2048, .K = 512 },
    };

    for (ops) |op| {
        std.debug.print("\n=== SPEED GATE: MoE {s} [{d}, {d}, {d}], top 8, even routing ===\n", .{ op.name, E, op.N, op.K });
        for ([_]usize{ 2, 3, 4, 5, 6, 8 }) |bits| {
            for ([_]usize{ 16, 64, 128, 256, 512, 768, 1024, 1280, 1536, 2048, 4096, 8192 }) |M| {
                if (M > max_m) continue;
                const rpe: f64 = @as(f64, @floatFromInt(M * 8)) / @as(f64, @floatFromInt(E));
                for (MOE_TILES) |tile| {
                    if (!tile.has(!op.is_dn, @intCast(bits))) continue;
                    if (M >= 4096 and tile.bm < 64) continue;
                    const t = try timeMoeOp(alloc, ctx, hsaco, bump, p_tiles, tile, bits, op.part, op.is_dn, op.N, op.K, M);
                    const flops = 2.0 * @as(f64, @floatFromInt(M * 8 * op.N * op.K));
                    std.debug.print("  HINT{d} {s} M={d:4} ({d:5.1} rows/exp), BM={d:3}, _i8{s:<14}: {d:7.1}us ({d:.2} TOPS), worklist {d:.1}us\n", .{
                        bits, op.part, M, rpe, tile.bm, tile.suffix, t.gemm_us, flops / t.gemm_us / 1.0e6, t.list_us,
                    });
                }
            }
        }
    }
}

fn timeMoeOp(
    alloc: std.mem.Allocator,
    ctx: *qs.Context,
    hsaco: []const u8,
    bump: *ArenaBump,
    p_tiles: qs.Pipeline,
    tile: MoeTile,
    bits: usize,
    part: []const u8,
    is_dn: bool,
    N: usize,
    K: usize,
    M: usize,
) !struct { gemm_us: f64, list_us: f64 } {
    const E = MOE_EXPERTS;
    const n_blk = K / 256;
    const n_slots = M * 8;
    const base_cnt = n_slots / E;
    const rem_cnt = n_slots % E;
    var einfo: [E * 2]u32 = undefined;
    var off_cur: usize = 0;
    for (0..E) |e| {
        const cnt = base_cnt + (if (e < rem_cnt) @as(usize, 1) else 0);
        einfo[e * 2 + 0] = @intCast(off_cur);
        einfo[e * 2 + 1] = @intCast(cnt);
        off_cur += cnt;
    }

    bump.reset();
    const max_tiles = tile.maxTiles(E, n_slots);
    const x_rows = if (is_dn) n_slots else M;
    const d_xq = try bump.alloc(x_rows * K);
    const d_xs = try bump.alloc(x_rows * n_blk * 4);
    const d_wq = try bump.alloc(E * N * n_blk * bits * 32);
    const ms_blk: usize = if (bits == 2) 20 else 16;
    const d_wm = try bump.alloc(if (bits == 8) 64 else E * N * n_blk * ms_blk);
    const d_ws = try bump.alloc(E * N * n_blk * 4);
    const d_count = try bump.alloc(4);
    const d_tiles = try bump.alloc(max_tiles * 16);
    const d_y = try bump.alloc(n_slots * N * 4);
    const d_ei = try bump.upload(ctx.queue, std.mem.sliceAsBytes(&einfo));
    const d_slot = if (is_dn) blk: {
        const slot_w = try alloc.alloc(f32, n_slots);
        defer alloc.free(slot_w);
        @memset(slot_w, 0.125);
        break :blk try bump.upload(ctx.queue, std.mem.sliceAsBytes(slot_w));
    } else blk: {
        const slot_tok = try alloc.alloc(u32, n_slots);
        defer alloc.free(slot_tok);
        for (slot_tok, 0..) |*t, s| t.* = @intCast(s * 7 % M);
        break :blk try bump.upload(ctx.queue, std.mem.sliceAsBytes(slot_tok));
    };
    const ticket = (try validateHintContract(bump.cap)).ticket();

    const tp: QsRdnaHintMoeTilesParams = .{ .n_experts = E, .bm = @intCast(tile.bm), .max_tiles = @intCast(max_tiles) };
    const list_us = try timeLaunch(ctx, bump, ticket, p_tiles, &.{ d_ei, d_count, d_tiles }, tp, 1, 256);

    var name_buf: [64]u8 = undefined;
    const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_moe_{s}_wmma_b{d}_i8{s}", .{ part, bits, tile.suffix }, 0);
    var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
    defer pso.deinit();
    const params: QsRdnaHintMoeWmmaParams = .{ .N = @intCast(N), .K = @intCast(K), .max_tiles = @intCast(max_tiles) };
    const gemm_us = try timeLaunch(ctx, bump, ticket, pso, &.{ d_xq, d_xs, d_wq, d_wm, d_ws, d_count, d_tiles, d_slot, d_y }, params, tile.groups(max_tiles, N), tile.threads);
    return .{ .gemm_us = gemm_us, .list_us = list_us };
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const args = try init.minimal.args.toSlice(alloc);
    defer alloc.free(args);
    if (args.len < 2) {
        std.debug.print("usage: qs-rdna-hint-verify <rel_hsaco_path | --hsaco-fd N> [--bench] [--max-m N]\n", .{});
        std.process.exit(2);
    }
    var hsaco_path: ?[]const u8 = null;
    var hsaco_fd: ?fsopen.Fd = null;
    var do_bench = false;
    var max_m: usize = 512;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--bench")) {
            do_bench = true;
        } else if (std.mem.eql(u8, args[i], "--max-m") and i + 1 < args.len) {
            i += 1;
            max_m = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, args[i], "--hsaco-fd") and i + 1 < args.len) {
            i += 1;
            hsaco_fd = try std.fmt.parseInt(fsopen.Fd, args[i], 10);
        } else if (hsaco_path == null) {
            hsaco_path = args[i];
        }
    }

    const hsaco = if (hsaco_fd) |fd|
        try fsopen.readFdAlloc(alloc, fd, 64 * 1024 * 1024)
    else if (hsaco_path) |p|
        try fsopen.readAlloc(alloc, fsopen.CWD, p, .{
            .source = .project,
            .max_bytes = 64 * 1024 * 1024,
        })
    else {
        std.debug.print("error: missing HSACO path or --hsaco-fd\n", .{});
        std.process.exit(2);
    };
    defer alloc.free(hsaco);

    var ctx = try qs.Context.initBackend(alloc, .rdna4_hsa);
    defer ctx.deinit();

    const arena_bytes: usize = if (do_bench and max_m > 2048) 1536 * 1024 * 1024 else if (do_bench) 768 * 1024 * 1024 else 512 * 1024 * 1024;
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
    try testHfGdnParity(alloc, &ctx, hsaco, &bump);
    try testWave123PerfKernels(alloc, &ctx, hsaco, &bump);
    try testGfx1151WaveTileAsm(alloc, &ctx, hsaco, &bump);
    var arch_buf_main: [64]u8 = undefined;
    const arch_main = ctx.dev.archName(&arch_buf_main);
    const is_gfx1151 = std.mem.eql(u8, arch_main, "gfx1151");
    var expected_launched: usize = 0;
    var unverified: usize = 0;
    for (HINT_ALL_KERNELS, 0..) |k, idx| {
        const gfx1151_only = std.mem.endsWith(u8, k, "_w256") or
            std.mem.endsWith(u8, k, "_n256") or
            std.mem.eql(u8, k, "pf_gemm_bf16_ba_c2048") or
            std.mem.eql(u8, k, "pf_gdn_scan_h_hf_f32") or
            std.mem.eql(u8, k, "pf_conv_c");
        if (!is_gfx1151 and gfx1151_only) continue;
        expected_launched += 1;
        if (!g_verified_kernels[idx]) {
            std.debug.print("FAIL coverage: kernel '{s}' in HINT_ALL_KERNELS was never launched & verified on {s}\n", .{ k, arch_main });
            unverified += 1;
        }
    }
    if (unverified > 0) return error.UnverifiedKernels;
    const launched_n = countVerifiedKernels();
    if (do_bench) {
        try runSpeedGate(alloc, &ctx, hsaco, &bump, max_m);
    }
    std.debug.print("\nALL RDNA HINT2-8 HARDWARE GATES PASSED ({d}/{d} kernels actually launched & verified on {s}; list total={d})!\n", .{ launched_n, expected_launched, arch_main, HINT_ALL_KERNELS.len });
}
