// SPDX-License-Identifier: Apache-2.0
//! Gather matmul owner (gather-materialize design rev 2): the host rules of stock MLX's
//! `GatherMM::eval_gpu` and `GatherQMM::eval_gpu`, ported from the v0.33.0 tag that built the
//! mlx-metal 0.33.0 wheel parity runs against. `mm:` cites the tag's
//! mlx/backend/metal/matmul.cpp, `q:` its quantized.cpp.
//!
//! Everything here is pure: routes, layouts, tiles and kernel names from shapes, strides and
//! device facts. Dims arrive already narrowed to stock's `int`. Only the M == 1 routes are
//! ported; stock's M > 1 and transpose=false routes stay refused (D6).

const std = @import("std");

/// Float dtypes the gather kernels are instantiated for.
pub const Float = enum {
    float16,
    bfloat16,
    float32,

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

fn ceilDiv(a: i32, b: i32) i32 {
    return @divTrunc(a + b - 1, b);
}

pub const MmRoute = enum { rhs_nax, rhs, gemv };

/// `GatherMM::eval_gpu` (mm:3034-3046) after the empty-input exits. Null for M > 1, where stock
/// takes gemv_t_gather (N == 1), gemv_wide_gather or the steel gather_mm (mm:3048-3059).
pub fn gatherMmRoute(M: i32, right_sorted: bool, nax: bool, tf32: bool, a_dt: Float) ?MmRoute {
    if (M != 1) return null;
    if (right_sorted) return if (nax and (tf32 or a_dt != .float32)) .rhs_nax else .rhs;
    return .gemv;
}

/// `gather_mv`'s matrix orientation for gather_mm's M == 1 call `gather_mv(b, a, ..., is_mv =
/// false)` (mm:3045): the vector-matrix product flips b's transpose (mm:2640), so a row-major b
/// takes gemv_t_gather and a transposed-view b takes gemv_gather.
pub fn gemvTransposeMat(b_transposed: bool) bool {
    return !b_transposed;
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

pub const QmmRoute = enum { rhs_nax, rhs, qmv };

/// `GatherQMM::eval_gpu` (q:2754-2817) and `gather_qmm_rhs`'s NAX choice (q:2273-2274). `B` is
/// out.size / M / N, `E` the expert count. Null where stock takes gather_qmm (M >= vector_limit,
/// which is at least 4, q:2747) or gather_qvm (transpose = false).
pub fn gatherQmmRoute(M: i32, B: i32, E: i32, right_sorted: bool, transpose: bool, nax: bool, tf32: bool, x_dt: Float) ?QmmRoute {
    if (M == 1 and B >= 16 and right_sorted and @divTrunc(B, E) >= 4) {
        return if (nax and (tf32 or x_dt != .float32)) .rhs_nax else .rhs;
    }
    if (M != 1 or !transpose) return null;
    return .qmv;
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

test "gather host rules: GatherMM and GatherQMM route order" {
    try testing.expectEqual(MmRoute.rhs_nax, gatherMmRoute(1, true, true, true, .float32).?);
    try testing.expectEqual(MmRoute.rhs, gatherMmRoute(1, true, true, false, .float32).?);
    try testing.expectEqual(MmRoute.rhs_nax, gatherMmRoute(1, true, true, false, .float16).?);
    try testing.expectEqual(MmRoute.rhs, gatherMmRoute(1, true, false, true, .float16).?);
    try testing.expectEqual(MmRoute.gemv, gatherMmRoute(1, false, true, true, .float16).?);
    try testing.expect(gatherMmRoute(2, true, true, true, .float16) == null);
    try testing.expect(gemvTransposeMat(false));
    try testing.expect(!gemvTransposeMat(true));

    // B >= 16 and B / E >= 4 (q:2754), integer division.
    try testing.expectEqual(QmmRoute.rhs, gatherQmmRoute(1, 16, 4, true, true, false, true, .float16).?);
    try testing.expectEqual(QmmRoute.rhs_nax, gatherQmmRoute(1, 16, 4, true, true, true, true, .float32).?);
    try testing.expectEqual(QmmRoute.rhs, gatherQmmRoute(1, 16, 4, true, true, true, false, .float32).?);
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 15, 3, true, true, false, true, .float16).?);
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 19, 5, true, true, false, true, .float16).?);
    try testing.expectEqual(QmmRoute.qmv, gatherQmmRoute(1, 16, 4, false, true, false, true, .float16).?);
    try testing.expect(gatherQmmRoute(1, 16, 4, false, false, false, true, .float16) == null);
    try testing.expect(gatherQmmRoute(2, 16, 4, false, true, false, true, .float16) == null);
}

test "gather host rules: qmv fast rule and tiles" {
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
    try testing.expectEqualStrings("affine_gather_qmv_fast_float16_t_gs_64_b_4_hgs_0", qmvName(true, .float16, 64, 4).slice());
    try testing.expectEqualStrings("affine_gather_qmv_float_gs_32_b_3_hgs_0", qmvName(false, .float32, 32, 3).slice());
    try testing.expectEqualStrings("affine_gather_qmm_rhs_float16_t_gs_64_b_4_hgs_0_t_1", qmmRhsName(false, .float16, 64, 4, true, qmmRhsTiles(false, 64, 4)).slice());
    try testing.expectEqualStrings("affine_gather_qmm_rhs_nax_float_gs_128_b_8_hgs_0_t_0_bm_32_bn_64", qmmRhsName(true, .float32, 128, 8, false, qmmRhsTiles(true, 64, 4)).slice());
}
