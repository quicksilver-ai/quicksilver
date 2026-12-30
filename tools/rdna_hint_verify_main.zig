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
    "qs_fmt_hint_v2_unpack_b2_i8",         "qs_fmt_hint_v2_unpack_b3_i8",         "qs_fmt_hint_v2_unpack_b4_i8",
    "qs_fmt_hint_v2_unpack_b5_i8",         "qs_fmt_hint_v2_unpack_b6_i8",         "qs_fmt_hint_fwht256_f32",
    "qs_fmt_hint_fwht256_quant_i8",        "qs_fmt_hint_swiglu_fwht256_f32",      "qs_fmt_hint_swiglu_fwht256_quant_i8",
    "qs_rdna_hint_gemv_b4_f32",            "qs_rdna_hint_gemv_b5_f32",            "qs_rdna_hint_gemv_b6_f32",
    "qs_rdna_hint_gemv_b8_f32",            "qs_rdna_hint_moe_gu_b2_f32",          "qs_rdna_hint_moe_gu_b3_f32",
    "qs_rdna_hint_moe_gu_b4_f32",          "qs_rdna_hint_moe_gu_b5_f32",          "qs_rdna_hint_moe_gu_b6_f32",
    "qs_rdna_hint_moe_gu_b8_f32",          "qs_rdna_hint_moe_dn_b2_f32",          "qs_rdna_hint_moe_dn_b3_f32",
    "qs_rdna_hint_moe_dn_b4_f32",          "qs_rdna_hint_moe_dn_b5_f32",          "qs_rdna_hint_moe_dn_b6_f32",
    "qs_rdna_hint_moe_dn_b8_f32",          "qs_rdna_hint_gemm_wmma_b4_i8",        "qs_rdna_hint_gemm_wmma_b5_i8",
    "qs_rdna_hint_gemm_wmma_b6_i8",        "qs_rdna_hint_gemm_wmma_b8_i8",        "qs_rdna_hint_moe_gu_wmma_b2_i8",
    "qs_rdna_hint_moe_gu_wmma_b3_i8",      "qs_rdna_hint_moe_gu_wmma_b4_i8",      "qs_rdna_hint_moe_gu_wmma_b5_i8",
    "qs_rdna_hint_moe_gu_wmma_b6_i8",      "qs_rdna_hint_moe_gu_wmma_b8_i8",      "qs_rdna_hint_moe_dn_wmma_b2_i8",
    "qs_rdna_hint_moe_dn_wmma_b3_i8",      "qs_rdna_hint_moe_dn_wmma_b4_i8",      "qs_rdna_hint_moe_dn_wmma_b5_i8",
    "qs_rdna_hint_moe_dn_wmma_b6_i8",      "qs_rdna_hint_moe_dn_wmma_b8_i8",      "qs_rdna_hint_gemm_wmma_b4_i8_t128",
    "qs_rdna_hint_gemm_wmma_b5_i8_t128",   "qs_rdna_hint_gemm_wmma_b6_i8_t128",   "qs_rdna_hint_gemm_wmma_b8_i8_t128",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_t32",  "qs_rdna_hint_moe_gu_wmma_b3_i8_t32",  "qs_rdna_hint_moe_gu_wmma_b4_i8_t32",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_t32",  "qs_rdna_hint_moe_gu_wmma_b6_i8_t32",  "qs_rdna_hint_moe_gu_wmma_b8_i8_t32",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_t32",  "qs_rdna_hint_moe_dn_wmma_b3_i8_t32",  "qs_rdna_hint_moe_dn_wmma_b4_i8_t32",
    "qs_rdna_hint_moe_dn_wmma_b5_i8_t32",  "qs_rdna_hint_moe_dn_wmma_b6_i8_t32",  "qs_rdna_hint_moe_dn_wmma_b8_i8_t32",
    "qs_rdna_hint_moe_gu_wmma_b2_i8_k256", "qs_rdna_hint_moe_gu_wmma_b3_i8_k256", "qs_rdna_hint_moe_gu_wmma_b4_i8_k256",
    "qs_rdna_hint_moe_gu_wmma_b5_i8_k256", "qs_rdna_hint_moe_gu_wmma_b6_i8_k256", "qs_rdna_hint_moe_gu_wmma_b8_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b2_i8_k256", "qs_rdna_hint_moe_dn_wmma_b3_i8_k256", "qs_rdna_hint_moe_dn_wmma_b4_i8_k256",
    "qs_rdna_hint_moe_dn_wmma_b5_i8_k256", "qs_rdna_hint_moe_dn_wmma_b6_i8_k256", "qs_rdna_hint_moe_dn_wmma_b8_i8_k256",
    "qs_rdna_hint_moe_tiles",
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

/// Output tile of a dense WMMA kernel: `side x side`.
const DenseTile = struct {
    suffix: []const u8,
    side: usize,

    fn groups(self: DenseTile, M: usize, N: usize) u32 {
        return @intCast(((N + self.side - 1) / self.side) * ((M + self.side - 1) / self.side));
    }

    fn threads(self: DenseTile) u32 {
        return @intCast(self.side * self.side / 32);
    }
};
const DENSE_TILES = [_]DenseTile{ .{ .suffix = "", .side = 64 }, .{ .suffix = "_t128", .side = 128 } };

/// Tile of a grouped MoE WMMA kernel: `bm` rows by `4 * bm` columns, 128 threads.
const MoeTile = struct {
    suffix: []const u8,
    bm: usize,

    /// Most tiles that `n_slots` rows in `n_experts` groups can need.
    fn maxTiles(self: MoeTile, n_experts: usize, n_slots: usize) usize {
        return n_experts + n_slots / self.bm;
    }

    fn groups(self: MoeTile, max_tiles: usize, N: usize) u32 {
        return @intCast(max_tiles * ((N + 4 * self.bm - 1) / (4 * self.bm)));
    }
};
const MOE_TILES = [_]MoeTile{
    .{ .suffix = "", .bm = 16 },
    .{ .suffix = "_k256", .bm = 16 },
    .{ .suffix = "_t32", .bm = 32 },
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

    // Rows per expert: an unused expert, and tiles that are full, partial and split.
    const cnts = [E]u32{ 1, 0, 3, 33, 7, 15, 16, 48 };
    const n_slots: usize = 1 + 3 + 33 + 7 + 15 + 16 + 48;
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
                try enc.launchThreadgroups(ticket, .{ tile.groups(max_tiles, N), 1, 1 }, .{ 128, 1, 1 });
                enc.end();
                _ = try cb.commitAndWait();

                const got_b = try alloc.alignedAlloc(u8, .of(f32), n_slots * N * 4 + GUARD_BYTES);
                defer alloc.free(got_b);
                try bump.arena.buf.copyToHost(ctx.queue, got_b, d_y);
                try checkGuard(got_b, n_slots * N * 4, kname);
                try expectF32BitsEqOrNan(std.mem.bytesAsSlice(f32, got_b[0 .. n_slots * N * 4]), want, kname);
            }
        }
        std.debug.print("  PASS MoE WMMA HINT{d}: worklist, GU + DN, 16-, 16x256- and 32-row tiles (rows per expert {any}, N={d}, K={d}, NaN row) 0-ULP!\n", .{ bits, cnts, N, K });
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
                var name_buf: [64]u8 = undefined;
                const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_gemm_wmma_b{d}_i8{s}", .{ bits, tile.suffix }, 0);
                var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
                defer pso.deinit();
                const us = try timeLaunch(ctx, bump, ticket, pso, &.{ d_x_q, d_x_s, d_wq, d_wm, d_ws, d_y }, wp, tile.groups(M, N), tile.threads());
                std.debug.print("            {d:3}x{d:<3} tile inline={d:7.1}us ({d:.2} TOPS)\n", .{ tile.side, tile.side, us, flops / us / 1.0e6 });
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

/// Gate and up of the grouped MoE with the real shape, 16- against 32-row tiles. The rows are spread
/// evenly over the experts; real routing is uneven, so the served choice needs a run with a real prompt.
fn runMoeSpeedGate(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump, max_m: usize) !void {
    const E = MOE_GATE_EXPERTS;
    const N = MOE_GATE_N;
    const K: usize = 2048;
    std.debug.print("\n=== SPEED GATE: MoE gate+up [{d}, {d}, {d}], top 8, even routing ===\n", .{ E, N, K });

    var p_tiles = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_tiles", .fast);
    defer p_tiles.deinit();
    for ([_]usize{ 4, 5 }) |bits| {
        for ([_]usize{ 64, 256, 512, 2048 }) |M| {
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
    const gemm_us = try timeLaunch(ctx, bump, ticket, pso, &.{ d_xq, d_xs, d_wq, d_wm, d_ws, d_count, d_tiles, d_slot, d_y }, params, tile.groups(max_tiles, N), 128);
    return .{ .gemm_us = gemm_us, .list_us = list_us };
}

/// Tests whether a power-of-two row stride makes the first read of the weights slow. A row of `K` codes
/// is `K * bits / 8` bytes: 1024 for HINT4 and 2048 for HINT8 at `K = 2048`, never a power of two for
/// the other cases here. Each case runs in both orders, so that a clock ramp shows as a difference
/// between the passes.
fn runStrideProbe(alloc: std.mem.Allocator, ctx: *qs.Context, hsaco: []const u8, bump: *ArenaBump) !void {
    const Case = struct { bits: usize, K: usize };
    const dense = [_]Case{
        .{ .bits = 4, .K = 1792 }, .{ .bits = 4, .K = 2048 }, .{ .bits = 4, .K = 2304 },
        .{ .bits = 5, .K = 1792 }, .{ .bits = 5, .K = 2048 }, .{ .bits = 5, .K = 2304 },
        .{ .bits = 8, .K = 1792 }, .{ .bits = 8, .K = 2048 }, .{ .bits = 8, .K = 2304 },
    };
    var p_tiles = try ctx.dev.compileKernel(.hsaco, hsaco, "qs_rdna_hint_moe_tiles", .fast);
    defer p_tiles.deinit();

    for ([_]bool{ false, true }) |reverse| {
        std.debug.print("\n=== STRIDE PROBE, {s} order: weights per ns ===\n", .{if (reverse) "reverse" else "forward"});
        for (0..dense.len) |i| {
            const c = dense[if (reverse) dense.len - 1 - i else i];
            const N: usize = 12288;
            const M: usize = 64;
            const n_blk = c.K / 256;
            for (DENSE_TILES) |tile| {
                bump.reset();
                const d_xq = try bump.alloc(M * c.K);
                const d_xs = try bump.alloc(M * n_blk * 4);
                const d_wq = try bump.alloc(N * n_blk * c.bits * 32);
                const d_wm = try bump.alloc(N * n_blk * 16);
                const d_ws = try bump.alloc(N * n_blk * 4);
                const d_y = try bump.alloc(M * N * 4);
                const ticket = try validateHintTicket(bump.cap);
                var name_buf: [64]u8 = undefined;
                const kname = try std.fmt.bufPrintSentinel(&name_buf, "qs_rdna_hint_gemm_wmma_b{d}_i8{s}", .{ c.bits, tile.suffix }, 0);
                var pso = try ctx.dev.compileKernel(.hsaco, hsaco, kname, .fast);
                defer pso.deinit();
                const params: QsRdnaHintWmmaParams = .{ .M = M, .N = N, .K = @intCast(c.K), .y_stride = N, .y_col_off = 0 };
                const us = try timeLaunch(ctx, bump, ticket, pso, &.{ d_xq, d_xs, d_wq, d_wm, d_ws, d_y }, params, tile.groups(M, N), tile.threads());
                std.debug.print("  dense HINT{d} K={d} (row {d:4} B) _i8{s}: {d:7.1}us, {d:6.1}\n", .{ c.bits, c.K, c.K * c.bits / 8, tile.suffix, us, @as(f64, @floatFromInt(N * c.K)) / us / 1.0e3 });
            }
        }
        for (0..6) |i| { // the HINT4 and HINT5 cases
            const c = dense[if (reverse) 5 - i else i];
            for (MOE_TILES) |tile| {
                const t = try timeMoeGateUp(alloc, ctx, hsaco, bump, p_tiles, tile, c.bits, c.K, 256);
                const weights: f64 = @floatFromInt(MOE_GATE_EXPERTS * MOE_GATE_N * c.K);
                std.debug.print("  MoE   HINT{d} K={d} (row {d:4} B) _i8{s}: {d:7.1}us, {d:6.1}\n", .{ c.bits, c.K, c.K * c.bits / 8, tile.suffix, t.gemm_us, weights / t.gemm_us / 1.0e3 });
            }
        }
    }
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const args = try init.minimal.args.toSlice(alloc);
    defer alloc.free(args);
    if (args.len < 2) {
        std.debug.print("usage: qs-rdna-hint-verify <hsaco_path> [--bench] [--max-m N] [--stride-probe]\n", .{});
        std.process.exit(2);
    }
    const hsaco_path = args[1];
    var do_bench = false;
    var do_stride_probe = false;
    var max_m: usize = 512;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--bench")) {
            do_bench = true;
        } else if (std.mem.eql(u8, args[i], "--stride-probe")) {
            do_stride_probe = true;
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

    try testUnpackAll30848(alloc, &ctx, hsaco, &bump);
    try testRotAndQuant(alloc, &ctx, hsaco, &bump);
    try testGemvAll(alloc, &ctx, hsaco, &bump);
    try testMoeDecAll(alloc, &ctx, hsaco, &bump);
    try testWmmaDenseAll(alloc, &ctx, hsaco, &bump);
    try testWmmaMoeAll(alloc, &ctx, hsaco, &bump);
    if (do_bench) {
        try runSpeedGate(alloc, &ctx, hsaco, &bump, max_m);
    }
    if (do_stride_probe) try runStrideProbe(alloc, &ctx, hsaco, &bump);
    std.debug.print("\nALL RDNA HINT2-8 HARDWARE GATES PASSED!\n", .{});
}
