// SPDX-License-Identifier: Apache-2.0
//! Gather matmul owner (gather-materialize design rev 2): the host rules of stock MLX's
//! `GatherMM::eval_gpu` and `GatherQMM::eval_gpu`, ported from the v0.33.0 tag that built the
//! mlx-metal 0.33.0 wheel parity runs against. `mm:` cites the tag's
//! mlx/backend/metal/matmul.cpp, `q:` its quantized.cpp, `dev:` its device.cpp.
//!
//! Everything here is pure: routes, layouts, tiles and kernel names from shapes, strides and
//! device facts. Dims arrive already narrowed to stock's `int`.

const std = @import("std");

/// Float dtypes the gather kernels are instantiated for.
pub const Float = enum {
    float16,
    bfloat16,
    float32,

    fn itemSize(self: Float) i64 {
        return if (self == .float32) 4 else 2;
    }

    /// `type_to_name` (backend/metal/utils.cpp): steel and gemv kernel names.
    fn typeName(self: Float) []const u8 {
        return @tagName(self);
    }

    /// `get_type_string` (backend/metal/utils.h): quantized kernel names.
    fn typeString(self: Float) []const u8 {
        return switch (self) {
            .float16 => "float16_t",
            .bfloat16 => "bfloat16_t",
            .float32 => "float",
        };
    }
};

/// Architecture facts stock reads from `Device` (dev:732-744).
pub const Arch = struct {
    /// `get_architecture_gen`: the two digits before the last character, each 0 unless a digit.
    gen: u8,
    /// `get_architecture().back()`: 'p' phone, 'g' base, 's' Max, 'd' Ultra.
    size: u8,

    pub fn parse(name: []const u8) Arch {
        if (name.len == 0) return .{ .gen = 0, .size = 0 };
        var gen: u8 = 0;
        if (name.len >= 3) {
            gen = digitOrZero(name[name.len - 3]) * 10 + digitOrZero(name[name.len - 2]);
        }
        return .{ .gen = gen, .size = name[name.len - 1] };
    }

    fn digitOrZero(c: u8) u8 {
        return if (std.ascii.isDigit(c)) c - '0' else 0;
    }
};

/// Leading dimension and transpose flag of a matrix operand as stock reads it in place.
pub const Layout = struct {
    transposed: bool,
    ld: i64,
};

/// `check_transpose` (mm:28-44). Null: stock copies the operand to row-contiguous, after which
/// it is `.{ .transposed = false, .ld = shape[-1] }`.
pub fn checkTranspose(shape: []const i32, strides: []const i64, is_vector: bool) ?Layout {
    const n = shape.len;
    const stx = strides[n - 2];
    const sty = strides[n - 1];
    if (sty == 1 and (!is_vector or stx == shape[n - 1])) return .{ .transposed = false, .ld = stx };
    if (stx == 1 and (!is_vector or sty == shape[n - 2])) return .{ .transposed = true, .ld = sty };
    return null;
}

/// `ensure_batch_contiguous` (mm:58-83). Null: stock copies to row-contiguous, after which it is
/// `.{ .transposed = false, .ld = shape[-1] }`.
pub fn batchContiguous(shape: []const i32, strides: []const i64, row_contiguous: bool) ?Layout {
    const n = shape.len;
    if (row_contiguous) return .{ .transposed = false, .ld = strides[n - 2] };
    var i: usize = 0;
    while (i + 3 < n) : (i += 1) {
        if (strides[i + 1] * shape[i + 1] != strides[i]) return null;
    }
    const stx = strides[n - 2];
    const sty = strides[n - 1];
    const K = shape[n - 2];
    const N = shape[n - 1];
    if (sty == 1 and (N != 1 or stx == N)) return .{ .transposed = false, .ld = stx };
    if (stx == 1 and (N != 1 or sty == K)) return .{ .transposed = true, .ld = sty };
    return null;
}

pub const WideConfig = struct {
    vecs_per_tg: i32,
    k_lanes: i32,
    grid_x: i32,
};

/// `gemv_wide_config` (mm:1472-1533). Offsets are in bytes, as stock's `array::offset()`.
pub fn gemvWideConfig(
    arch: Arch,
    out_dt: ?Float,
    M: i32,
    N: i32,
    K: i32,
    mat_ld: i64,
    vec_ld: i64,
    mat_offset: i64,
    vec_offset: i64,
    mat_batch_strides: []const i64,
    vec_batch_strides: []const i64,
) ?WideConfig {
    if (arch.gen < 15) return null;
    const dt = out_dt orelse return null;
    const vec4_bytes = 4 * dt.itemSize();
    const vec4_aligned = @rem(mat_offset, vec4_bytes) == 0 and @rem(vec_offset, vec4_bytes) == 0 and
        @rem(mat_ld, 4) == 0 and @rem(vec_ld, 4) == 0 and allAligned(mat_batch_strides, 4) and allAligned(vec_batch_strides, 4);
    if (M <= 1 or N <= 1 or @rem(K, 4) != 0 or !vec4_aligned) return null;
    const tile_cap: i32 = if (dt == .float32) 4 else 5;
    const passes = ceilDiv(M, tile_cap);
    if (passes > 3) return null;
    const vocab_wide = N >= 65536;
    const full_simd = passes == 1 or N <= 64;
    return .{
        .vecs_per_tg = @divTrunc(M + passes - 1, passes),
        .k_lanes = if (full_simd) 32 else 16,
        .grid_x = if (vocab_wide) 1 else passes,
    };
}

fn allAligned(strides: []const i64, alignment: i64) bool {
    for (strides) |s| {
        if (@rem(s, alignment) != 0) return false;
    }
    return true;
}

fn ceilDiv(a: i32, b: i32) i32 {
    return @divTrunc(a + b - 1, b);
}

pub const MmRoute = enum { rhs_nax, rhs, gemv, gemv_t, wide, steel };

/// `GatherMM::eval_gpu` (mm:3034-3059) after the empty-input exits. `wide` is whether
/// `gather_mm_wide` (mm:2745-2802) accepts the layout.
pub fn gatherMmRoute(M: i32, N: i32, right_sorted: bool, nax: bool, tf32: bool, a_dt: Float, wide: bool) MmRoute {
    if (M == 1 and right_sorted) {
        return if (nax and (tf32 or a_dt != .float32)) .rhs_nax else .rhs;
    }
    if (M == 1) return .gemv;
    if (N == 1) return .gemv_t;
    if (wide) return .wide;
    return .steel;
}

/// Operand layout `gather_mm_wide` reads (mm:2759-2786); null when it declines before the config.
pub const WideOperands = struct {
    ldb: i64,
    /// a is read in place; otherwise stock copies it to row-contiguous first.
    a_direct: bool,
    lda: i64,
    vec_offset: i64,
};

pub fn wideOperands(a_shape: []const i32, a_strides: []const i64, a_offset: i64, b_strides: []const i64) ?WideOperands {
    const nb = b_strides.len;
    if (b_strides[nb - 1] == 1 or b_strides[nb - 2] != 1) return null;
    const na = a_strides.len;
    const a_direct = a_strides[na - 1] == 1;
    if (!a_direct and a_strides[na - 2] == 1) return null;
    return .{
        .ldb = b_strides[nb - 1],
        .a_direct = a_direct,
        .lda = if (a_direct) a_strides[na - 2] else a_shape[na - 1],
        .vec_offset = if (a_direct) a_offset else 0,
    };
}

pub const SteelTiles = struct {
    bm: i32,
    bn: i32,
    bk: i32,
    wm: i32,
    wn: i32,
};

/// `gather_mm_rhs` (mm:2393-2394) and `gather_mm_rhs_nax` (mm:2519-2529). `M` is the gathered
/// row count (a broadcast to the indices), `num_groups` the expert count.
pub fn rhsTiles(nax: bool, M: i32, num_groups: i32) SteelTiles {
    if (!nax) return .{ .bm = 16, .bn = 64, .bk = 16, .wm = 1, .wn = 2 };
    const per_group = @divTrunc(M, num_groups);
    if (per_group > 48) return .{ .bm = 64, .bn = 128, .bk = 128, .wm = 2, .wn = 4 };
    if (per_group > 24) return .{ .bm = 32, .bn = 128, .bk = 128, .wm = 1, .wn = 4 };
    return .{ .bm = 16, .bn = 128, .bk = 128, .wm = 1, .wn = 4 };
}

/// `tiles_m` of the rhs kernels (mm:2451, q:2235): bounded by the group boundaries.
pub fn rhsTilesM(M: i32, bm: i32, num_groups: i32) i32 {
    return @min(M, ceilDiv(M, bm) + num_groups - 1);
}

pub const MvTiles = struct {
    bm: i32 = 1,
    bn: i32 = 1,
    sm: i32 = 1,
    sn: i32 = 32,
    tm: i32 = 4,
    tn: i32 = 4,
    n_out_per_tgp: i32 = 0,
};

/// `gather_mv` tile choice (mm:2658-2697); `transpose_mat` already includes the `!is_mv` flip.
pub fn gemvGatherTiles(transpose_mat: bool, in_vector_len: i32, out_vector_len: i32) MvTiles {
    var t: MvTiles = .{};
    if (transpose_mat) {
        if (in_vector_len >= 8192 and out_vector_len >= 2048) {
            t.sm = 4;
            t.sn = 8;
        } else {
            t.sm = 8;
            t.sn = 4;
        }
        t.bn = if (out_vector_len >= 2048) 16 else if (out_vector_len >= 512) 4 else 2;
        if (out_vector_len < t.tn) t.tn = 1;
        t.n_out_per_tgp = t.bn * t.sn * t.tn;
    } else {
        t.bm = if (out_vector_len >= 4096) 8 else 4;
        t.sn = 32;
        if (out_vector_len < t.tm) t.tm = 1;
        t.n_out_per_tgp = t.bm * t.sm * t.tm;
    }
    return t;
}

pub const QmmRoute = enum { rhs_nax, rhs, qmm, qmv, qvm };

/// `GatherQMM::eval_gpu` (q:2747-2835) and `gather_qmm_rhs`'s NAX choice (q:2273-2274).
/// `B` is out.size / M / N, `E` the expert count.
pub fn gatherQmmRoute(M: i32, B: i32, E: i32, right_sorted: bool, transpose: bool, vector_limit: i32, nax: bool, tf32: bool, x_dt: Float) QmmRoute {
    if (M == 1 and B >= 16 and right_sorted and @divTrunc(B, E) >= 4) {
        return if (nax and (tf32 or x_dt != .float32)) .rhs_nax else .rhs;
    }
    if (M >= vector_limit) return .qmm;
    return if (transpose) .qmv else .qvm;
}

/// `GatherQMM::eval_gpu`'s `vector_limit` (q:2747): `get_qmv_batch_limit` when transposed, else 4.
pub fn qmmVectorLimit(transpose: bool, K: i32, N: i32, arch: Arch) i32 {
    return if (transpose) qmvBatchLimit(K, N, arch) else 4;
}

/// `get_qmv_batch_limit` (q:89-147).
fn qmvBatchLimit(D: i32, O: i32, arch: Arch) i32 {
    const small = D <= 2048 and O <= 2048;
    const medium = D <= 4096 and O <= 4096;
    if (arch.gen >= 17 and arch.size != 'd') return if (small) 33 else if (medium) 25 else 13;
    if (arch.gen >= 15 and arch.size != 'd') return if (small) 13 else if (medium) 15 else 13;
    if (arch.size == 'd') return if (small) 32 else if (medium) 18 else 12;
    if (arch.gen >= 13) return if (small) 14 else if (medium) 10 else if (arch.gen == 13 and arch.size == 's') 7 else 6;
    return if (small) 18 else if (medium) 12 else 10;
}

/// `gather_qmv`'s fast-kernel rule (q:2004): N % bn == 0 and K a multiple of `qmv_fast_k_alignment`.
pub fn qmvFast(N: i32, K: i32, bits: i32) bool {
    return @rem(N, 8) == 0 and @rem(K, qmvFastKAlignment(bits)) == 0;
}

/// `qmv_fast_k_alignment` (q:151-153) with `get_pack_factor(bits, 32)` (backend/common/quantized.h:5).
fn qmvFastKAlignment(bits: i32) i32 {
    const pack_factor: i32 = if (bits == 3 or bits == 5) 8 else if (bits == 6) 4 else @divTrunc(32, bits);
    return pack_factor * @as(i32, if (bits == 2) 1 else 2) * 32;
}

/// `gather_qmm_rhs` (q:2329-2330) and `gather_qmm_rhs_nax` (q:2169-2171). `M` is the gathered row count.
pub fn qmmRhsTiles(nax: bool, M: i32, E: i32) SteelTiles {
    if (!nax) return .{ .bm = 16, .bn = 32, .bk = 32, .wm = 1, .wn = 2 };
    return .{ .bm = if (@divTrunc(M, E) < 64) 32 else 64, .bn = 64, .bk = 64, .wm = 2, .wn = 2 };
}

/// A kernel name as stock builds it; the longest gather name is under 80 bytes.
pub const KernelName = struct {
    buf: [96]u8 = undefined,
    len: usize = 0,

    pub fn slice(self: *const KernelName) []const u8 {
        return self.buf[0..self.len];
    }

    fn print(comptime fmt: []const u8, args: anytype) KernelName {
        var k: KernelName = .{};
        k.len = (std.fmt.bufPrint(&k.buf, fmt, args) catch unreachable).len;
        return k;
    }
};

pub const offsets_kernel = "gather_mm_offsets";

/// mm:2404-2411 and mm:2539-2546.
pub fn rhsName(nax: bool, transpose_b: bool, a_dt: Float, out_dt: Float, t: SteelTiles) KernelName {
    return .print("steel_gather_mm_rhs{s}_n{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
        if (nax) "_nax" else "",
        @as(u8, if (transpose_b) 't' else 'n'),
        a_dt.typeName(),
        out_dt.typeName(),
        t.bm,
        t.bn,
        t.bk,
        t.wm,
        t.wn,
    });
}

/// mm:2686, mm:2696 and mm:2700-2704.
pub fn gemvGatherName(transpose_mat: bool, out_dt: Float, t: MvTiles) KernelName {
    return .print("gemv{s}_gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{
        if (transpose_mat) "_t" else "",
        out_dt.typeName(),
        t.bm,
        t.bn,
        t.sm,
        t.sn,
        t.tm,
        t.tn,
    });
}

/// `gemv_wide_kernel_name` (mm:1462-1470) with prefix "gemv_wide_gather_" (mm:2830).
pub fn wideGatherName(out_dt: Float, cfg: WideConfig) KernelName {
    return .print("gemv_wide_gather_{s}_nv{d}_kl{d}", .{ out_dt.typeName(), cfg.vecs_per_tg, cfg.k_lanes });
}

/// q:2005-2013, affine and no global scale.
pub fn qmvName(fast: bool, x_dt: Float, group_size: i32, bits: i32) KernelName {
    return .print("affine_gather_qmv{s}_{s}_gs_{d}_b_{d}_hgs_0", .{
        if (fast) "_fast" else "",
        x_dt.typeString(),
        group_size,
        bits,
    });
}

/// q:2180-2193 (NAX, with the tile) and q:2339-2348.
pub fn qmmRhsName(nax: bool, x_dt: Float, group_size: i32, bits: i32, transpose: bool, t: SteelTiles) KernelName {
    if (nax) {
        return .print("affine_gather_qmm_rhs_nax_{s}_gs_{d}_b_{d}_hgs_0_t_{d}_bm_{d}_bn_{d}", .{
            x_dt.typeString(),
            group_size,
            bits,
            @intFromBool(transpose),
            t.bm,
            t.bn,
        });
    }
    return .print("affine_gather_qmm_rhs_{s}_gs_{d}_b_{d}_hgs_0_t_{d}", .{
        x_dt.typeString(),
        group_size,
        bits,
        @intFromBool(transpose),
    });
}

const testing = std.testing;

test "gather host rules: architecture gen and size as stock parses them" {
    try testing.expectEqual(Arch{ .gen = 17, .size = 's' }, Arch.parse("applegpu_g17s"));
    try testing.expectEqual(Arch{ .gen = 15, .size = 'g' }, Arch.parse("applegpu_g15g"));
    try testing.expectEqual(Arch{ .gen = 13, .size = 'd' }, Arch.parse("applegpu_g13d"));
    // Non-digits read as 0, as `ag_tens`/`ag_ones` do (dev:741-742).
    try testing.expectEqual(Arch{ .gen = 7, .size = 'x' }, Arch.parse("ab7x"));
    try testing.expectEqual(Arch{ .gen = 0, .size = 'p' }, Arch.parse("p"));
    try testing.expectEqual(Arch{ .gen = 0, .size = 0 }, Arch.parse(""));
}

test "gather host rules: check_transpose and ensure_batch_contiguous" {
    // Row-major [K=3, N=4].
    try testing.expectEqual(Layout{ .transposed = false, .ld = 4 }, checkTranspose(&.{ 3, 4 }, &.{ 4, 1 }, false).?);
    // Transposed view of [4, 3]: strides (1, 3).
    try testing.expectEqual(Layout{ .transposed = true, .ld = 3 }, checkTranspose(&.{ 3, 4 }, &.{ 1, 3 }, false).?);
    // A padded row is fine for a matrix and copied for a vector.
    try testing.expectEqual(Layout{ .transposed = false, .ld = 8 }, checkTranspose(&.{ 3, 4 }, &.{ 8, 1 }, false).?);
    try testing.expect(checkTranspose(&.{ 3, 4 }, &.{ 8, 1 }, true) == null);
    try testing.expect(checkTranspose(&.{ 3, 4 }, &.{ 8, 2 }, false) == null);

    try testing.expectEqual(Layout{ .transposed = false, .ld = 4 }, batchContiguous(&.{ 2, 3, 4 }, &.{ 12, 4, 1 }, true).?);
    // Transposed experts [E=2, K=3, N=4] as a view of [2, 4, 3].
    try testing.expectEqual(Layout{ .transposed = true, .ld = 3 }, batchContiguous(&.{ 2, 3, 4 }, &.{ 12, 1, 3 }, false).?);
    // The tag checks strides[i+1] * shape[i+1] == strides[i] (mm:65), not shape[i].
    try testing.expectEqual(Layout{ .transposed = true, .ld = 3 }, batchContiguous(&.{ 5, 2, 3, 4 }, &.{ 24, 12, 1, 3 }, false).?);
    try testing.expect(batchContiguous(&.{ 5, 2, 3, 4 }, &.{ 30, 12, 1, 3 }, false) == null);
    // N == 1 needs the other stride to match too.
    try testing.expect(batchContiguous(&.{ 2, 3, 1 }, &.{ 6, 2, 1 }, false) == null);
    try testing.expectEqual(Layout{ .transposed = false, .ld = 1 }, batchContiguous(&.{ 2, 3, 1 }, &.{ 3, 1, 1 }, false).?);
}

test "gather host rules: gemv_wide_config gates and tiles" {
    const g15: Arch = .{ .gen = 15, .size = 's' };
    const none: []const i64 = &.{};
    try testing.expectEqual(WideConfig{ .vecs_per_tg = 5, .k_lanes = 32, .grid_x = 1 }, gemvWideConfig(g15, .float16, 5, 128, 64, 64, 64, 0, 0, none, none).?);
    // f32 caps a tile at 4 vectors (mm:1517): M = 5 takes two passes of 3.
    try testing.expectEqual(WideConfig{ .vecs_per_tg = 3, .k_lanes = 16, .grid_x = 2 }, gemvWideConfig(g15, .float32, 5, 128, 64, 64, 64, 0, 0, none, none).?);
    try testing.expectEqual(WideConfig{ .vecs_per_tg = 3, .k_lanes = 32, .grid_x = 2 }, gemvWideConfig(g15, .float32, 5, 64, 64, 64, 64, 0, 0, none, none).?);
    try testing.expectEqual(WideConfig{ .vecs_per_tg = 4, .k_lanes = 16, .grid_x = 1 }, gemvWideConfig(g15, .float16, 12, 65536, 64, 64, 64, 0, 0, none, none).?);
    try testing.expect(gemvWideConfig(g15, .float16, 16, 128, 64, 64, 64, 0, 0, none, none) == null);
    try testing.expect(gemvWideConfig(g15, .float32, 13, 128, 64, 64, 64, 0, 0, none, none) == null);
    try testing.expect(gemvWideConfig(.{ .gen = 14, .size = 'g' }, .float16, 5, 128, 64, 64, 64, 0, 0, none, none) == null);
    try testing.expect(gemvWideConfig(g15, null, 5, 128, 64, 64, 64, 0, 0, none, none) == null);
    try testing.expect(gemvWideConfig(g15, .float16, 1, 128, 64, 64, 64, 0, 0, none, none) == null);
    try testing.expect(gemvWideConfig(g15, .float16, 5, 1, 64, 64, 64, 0, 0, none, none) == null);
    try testing.expect(gemvWideConfig(g15, .float16, 5, 128, 62, 64, 64, 0, 0, none, none) == null);
    // Byte alignment is 4 * itemsize: 8 for half types, 16 for f32 (mm:1503).
    try testing.expect(gemvWideConfig(g15, .float16, 5, 128, 64, 64, 64, 8, 0, none, none) != null);
    try testing.expect(gemvWideConfig(g15, .float32, 5, 128, 64, 64, 64, 8, 0, none, none) == null);
    try testing.expect(gemvWideConfig(g15, .float16, 5, 128, 64, 66, 64, 0, 0, none, none) == null);
    try testing.expect(gemvWideConfig(g15, .float16, 5, 128, 64, 64, 64, 0, 0, &.{ 4096, 6 }, none) == null);
}

test "gather host rules: gather_mm_wide operand layouts" {
    // b [E=2, K=64, N=32] as a transposed view of [2, 32, 64]; a row-major [3, 1, 64] at a byte offset.
    const b_t = [_]i64{ 2048, 1, 64 };
    try testing.expectEqual(WideOperands{ .ldb = 64, .a_direct = true, .lda = 64, .vec_offset = 128 }, wideOperands(&.{ 3, 1, 64 }, &.{ 64, 64, 1 }, 128, &b_t).?);
    // Row-major b is not a transposed view (mm:2759).
    try testing.expect(wideOperands(&.{ 3, 1, 64 }, &.{ 64, 64, 1 }, 0, &.{ 2048, 32, 1 }) == null);
    try testing.expect(wideOperands(&.{ 3, 1, 64 }, &.{ 64, 64, 1 }, 0, &.{ 2048, 2, 64 }) == null);
    // A transposed a declines (mm:2766); any other layout is copied to row-contiguous.
    try testing.expect(wideOperands(&.{ 3, 2, 64 }, &.{ 128, 1, 2 }, 0, &b_t) == null);
    try testing.expectEqual(WideOperands{ .ldb = 64, .a_direct = false, .lda = 64, .vec_offset = 0 }, wideOperands(&.{ 3, 2, 64 }, &.{ 512, 256, 2 }, 64, &b_t).?);
}

test "gather host rules: GatherMM and GatherQMM route order" {
    try testing.expectEqual(MmRoute.rhs_nax, gatherMmRoute(1, 64, true, true, true, .float32, false));
    try testing.expectEqual(MmRoute.rhs, gatherMmRoute(1, 64, true, true, false, .float32, false));
    try testing.expectEqual(MmRoute.rhs_nax, gatherMmRoute(1, 64, true, true, false, .float16, false));
    try testing.expectEqual(MmRoute.rhs, gatherMmRoute(1, 64, true, false, true, .float16, false));
    try testing.expectEqual(MmRoute.gemv, gatherMmRoute(1, 64, false, true, true, .float16, true));
    try testing.expectEqual(MmRoute.gemv_t, gatherMmRoute(4, 1, false, true, true, .float16, true));
    try testing.expectEqual(MmRoute.wide, gatherMmRoute(4, 64, true, true, true, .float16, true));
    try testing.expectEqual(MmRoute.steel, gatherMmRoute(4, 64, true, true, true, .float16, false));

    // B >= 16 and B / E >= 4 (q:2754), integer division.
    try testing.expectEqual(QmmRoute.rhs, gatherQmmRoute(1, 16, 4, true, true, 13, false, true, .float16));
    try testing.expectEqual(QmmRoute.rhs_nax, gatherQmmRoute(1, 16, 4, true, true, 13, true, true, .float32));
    try testing.expectEqual(QmmRoute.rhs, gatherQmmRoute(1, 16, 4, true, true, 13, true, false, .float32));
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 15, 3, true, true, 13, false, true, .float16));
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 19, 5, true, true, 13, false, true, .float16));
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 16, 4, false, true, 13, false, true, .float16));
    try testing.expectEqual(QmmRoute.qvm, gatherQmmRoute(1, 16, 4, false, false, 4, false, true, .float16));
    try testing.expectEqual(QmmRoute.qmm, gatherQmmRoute(13, 16, 4, false, true, 13, false, true, .float16));
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(12, 16, 4, false, true, 13, false, true, .float16));
}

test "gather host rules: qmv batch limit, fast rule and tiles" {
    try testing.expectEqual(@as(i32, 33), qmmVectorLimit(true, 2048, 2048, .{ .gen = 17, .size = 's' }));
    try testing.expectEqual(@as(i32, 13), qmmVectorLimit(true, 8192, 2048, .{ .gen = 17, .size = 's' }));
    try testing.expectEqual(@as(i32, 15), qmmVectorLimit(true, 4096, 4096, .{ .gen = 15, .size = 'g' }));
    try testing.expectEqual(@as(i32, 18), qmmVectorLimit(true, 4096, 4096, .{ .gen = 17, .size = 'd' }));
    try testing.expectEqual(@as(i32, 7), qmmVectorLimit(true, 8192, 8192, .{ .gen = 13, .size = 's' }));
    try testing.expectEqual(@as(i32, 6), qmmVectorLimit(true, 8192, 8192, .{ .gen = 14, .size = 'g' }));
    try testing.expectEqual(@as(i32, 10), qmmVectorLimit(true, 8192, 8192, .{ .gen = 12, .size = 'g' }));
    try testing.expectEqual(@as(i32, 4), qmmVectorLimit(false, 8192, 8192, .{ .gen = 17, .size = 's' }));

    // K step: 4 bits = 8 per u32 * 2 * 32 = 512; 2 bits = 16 * 1 * 32; 3 bits = 8 * 2 * 32; 6 bits = 4 * 2 * 32.
    try testing.expect(qmvFast(64, 512, 4));
    try testing.expect(!qmvFast(64, 256, 4));
    try testing.expect(qmvFast(64, 512, 2));
    try testing.expect(qmvFast(64, 512, 3));
    try testing.expect(qmvFast(64, 256, 6));
    try testing.expect(!qmvFast(60, 512, 4));

    try testing.expectEqual(SteelTiles{ .bm = 16, .bn = 128, .bk = 128, .wm = 1, .wn = 4 }, rhsTiles(true, 96, 4));
    try testing.expectEqual(SteelTiles{ .bm = 32, .bn = 128, .bk = 128, .wm = 1, .wn = 4 }, rhsTiles(true, 100, 4));
    try testing.expectEqual(SteelTiles{ .bm = 64, .bn = 128, .bk = 128, .wm = 2, .wn = 4 }, rhsTiles(true, 196, 4));
    try testing.expectEqual(SteelTiles{ .bm = 16, .bn = 64, .bk = 16, .wm = 1, .wn = 2 }, rhsTiles(false, 196, 4));
    try testing.expectEqual(@as(i32, 7), rhsTilesM(64, 16, 4));
    try testing.expectEqual(@as(i32, 3), rhsTilesM(3, 16, 8));
    try testing.expectEqual(@as(i32, 32), qmmRhsTiles(true, 255, 4).bm);
    try testing.expectEqual(@as(i32, 64), qmmRhsTiles(true, 256, 4).bm);

    try testing.expectEqual(MvTiles{ .bm = 4, .tm = 4, .n_out_per_tgp = 16 }, gemvGatherTiles(false, 64, 100));
    try testing.expectEqual(MvTiles{ .bm = 8, .tm = 4, .n_out_per_tgp = 32 }, gemvGatherTiles(false, 64, 4096));
    try testing.expectEqual(MvTiles{ .bm = 4, .tm = 1, .n_out_per_tgp = 4 }, gemvGatherTiles(false, 64, 3));
    try testing.expectEqual(MvTiles{ .bn = 2, .sm = 8, .sn = 4, .tn = 1, .n_out_per_tgp = 8 }, gemvGatherTiles(true, 64, 3));
    try testing.expectEqual(MvTiles{ .bn = 4, .sm = 8, .sn = 4, .n_out_per_tgp = 64 }, gemvGatherTiles(true, 64, 512));
    try testing.expectEqual(MvTiles{ .bn = 16, .sm = 4, .sn = 8, .n_out_per_tgp = 512 }, gemvGatherTiles(true, 8192, 2048));
}

test "gather host rules: kernel names match stock's strings" {
    const rt = rhsTiles(false, 64, 4);
    try testing.expectEqualStrings("steel_gather_mm_rhs_nt_float16_float16_bm16_bn64_bk16_wm1_wn2", rhsName(false, true, .float16, .float16, rt).slice());
    try testing.expectEqualStrings("steel_gather_mm_rhs_nax_nn_float32_float32_bm32_bn128_bk128_wm1_wn4", rhsName(true, false, .float32, .float32, rhsTiles(true, 100, 4)).slice());
    try testing.expectEqualStrings("gemv_t_gather_float32_bm1_bn2_sm8_sn4_tm4_tn1", gemvGatherName(true, .float32, gemvGatherTiles(true, 64, 3)).slice());
    try testing.expectEqualStrings("gemv_gather_float16_bm4_bn1_sm1_sn32_tm4_tn4", gemvGatherName(false, .float16, gemvGatherTiles(false, 64, 100)).slice());
    try testing.expectEqualStrings("gemv_wide_gather_float32_nv3_kl16", wideGatherName(.float32, .{ .vecs_per_tg = 3, .k_lanes = 16, .grid_x = 2 }).slice());
    try testing.expectEqualStrings("affine_gather_qmv_fast_float16_t_gs_64_b_4_hgs_0", qmvName(true, .float16, 64, 4).slice());
    try testing.expectEqualStrings("affine_gather_qmv_float_gs_32_b_3_hgs_0", qmvName(false, .float32, 32, 3).slice());
    try testing.expectEqualStrings("affine_gather_qmm_rhs_float16_t_gs_64_b_4_hgs_0_t_1", qmmRhsName(false, .float16, 64, 4, true, qmmRhsTiles(false, 64, 4)).slice());
    try testing.expectEqualStrings("affine_gather_qmm_rhs_nax_float_gs_128_b_8_hgs_0_t_0_bm_32_bn_64", qmmRhsName(true, .float32, 128, 8, false, qmmRhsTiles(true, 64, 4)).slice());
}
