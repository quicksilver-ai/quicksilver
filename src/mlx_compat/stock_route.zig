// SPDX-License-Identifier: Apache-2.0
//! Single route owner for stock MLX 0.33.0 matmul-family kernel selection (`#579` route-class).
//!
//! Float32 matrix-matrix multiply (`M > 1, N > 1`): line-by-line transliteration of stock MLX v0.33.0's
//! `backend/metal/matmul.cpp`:
//!   - `steel_matmul_axpby` (:995-1155)
//!   - `steel_matmul_regular_axpby_nax` (:178-357)
//!   - `steel_gemm_splitk_axpby_nax` (:730-922)
//!   - `steel_matmul_regular_axpby` (:360-530, `GEMM_TPARAM_MACRO` :82-171)
//!   - `steel_gemm_splitk_axpby` (:537-722)
//! Covers both NAX (`supports_nax && enable_tf32`) and non-NAX GPUs.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");

pub const KernelName = struct {
    buf: [96]u8 = undefined,
    len: usize = 0,

    pub fn slice(self: *const KernelName) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn sliceZ(self: *const KernelName) [:0]const u8 {
        return self.buf[0..self.len :0];
    }

    fn print(comptime fmt: []const u8, args: anytype) KernelName {
        var k: KernelName = .{};
        const s = std.fmt.bufPrint(k.buf[0 .. k.buf.len - 1], fmt, args) catch unreachable;
        k.len = s.len;
        k.buf[k.len] = 0;
        return k;
    }
};

// ============================================================================
// Float32 matrix-matrix multiply (`M > 1, N > 1`): stock MLX 0.33.0 steel GEMM
// ============================================================================

/// Exact ABI match to `mlx::steel::GEMMParams` (`steel/gemm/params.h`).
pub const GemmParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    tiles_n: i32,
    tiles_m: i32,
    batch_stride_a: i64,
    batch_stride_b: i64,
    batch_stride_d: i64,
    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,
    batch_ndim: i32,
};

comptime {
    std.debug.assert(@sizeOf(GemmParams) == 72);
    std.debug.assert(@offsetOf(GemmParams, "batch_stride_a") == 32);
    std.debug.assert(@offsetOf(GemmParams, "batch_ndim") == 64);
}

/// Exact ABI match to `mlx::steel::GEMMSpiltKParams` (`steel/gemm/params.h`).
pub const GemmSplitKParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    lda: i32,
    ldb: i32,
    ldc: i32,
    tiles_n: i32,
    tiles_m: i32,
    split_k_partitions: i32,
    split_k_partition_stride: i32,
    split_k_partition_size: i32,
    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,
};

comptime {
    std.debug.assert(@sizeOf(GemmSplitKParams) == 52);
    std.debug.assert(@offsetOf(GemmSplitKParams, "gemm_k_iterations_aligned") == 48);
}

pub const MatmulF32Call = struct {
    m: i32,
    n: i32,
    k: i32,
    batch_size_out: i32,
    batch_ndim: i32 = 1,
    transpose_a: bool,
    transpose_b: bool,
    supports_nax: bool,
    /// Trailing architecture size letter (`'p'`, `'g'`, `'s'`, `'c'`, `'d'`).
    arch_size: u8,
    /// Stock MLX 0.33.0 `env::enable_tf32()` default (`mlx/utils.h:193`) is `true`.
    enable_tf32: bool = true,
};

pub const SteelFusedPlan = struct {
    unit: metal_units.UnitId,
    math_mode: root.MathMode,
    bm: i32,
    bn: i32,
    bk: i32,
    wm: i32,
    wn: i32,
    swizzle_log: i32,
    tiles_n: i32,
    tiles_m: i32,
    has_batch: bool,
    align_m: bool,
    align_n: bool,
    align_k: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,

    pub fn fnConstants(self: SteelFusedPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        fc.putBool(10, self.has_batch) catch unreachable;
        fc.putBool(100, false) catch unreachable;
        fc.putBool(110, false) catch unreachable;
        fc.putBool(200, self.align_m) catch unreachable;
        fc.putBool(201, self.align_n) catch unreachable;
        fc.putBool(202, self.align_k) catch unreachable;
        return fc;
    }
};

pub const SteelSplitKPlan = struct {
    unit: metal_units.UnitId,
    accum_unit: metal_units.UnitId,
    math_mode: root.MathMode,
    bm: i32,
    bn: i32,
    bk: i32,
    wm: i32,
    wn: i32,
    swizzle_log: i32,
    tiles_n: i32,
    tiles_m: i32,
    split_k_partitions: i32,
    split_k_partition_stride: i32,
    split_k_partition_size: i32,
    gemm_k_iterations_aligned: i32,
    align_m: bool,
    align_n: bool,
    use_fn_constants: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,

    pub fn scratchElems(self: SteelSplitKPlan) ?i32 {
        return std.math.mul(i32, self.split_k_partitions, self.split_k_partition_stride) catch null;
    }

    pub fn fnConstants(self: SteelSplitKPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        if (self.use_fn_constants) {
            fc.putBool(200, self.align_m) catch unreachable;
            fc.putBool(201, self.align_n) catch unreachable;
        }
        return fc;
    }
};

pub const MatmulF32Route = union(enum) {
    fused_nax: SteelFusedPlan,
    splitk_nax: SteelSplitKPlan,
    fused: SteelFusedPlan,
    splitk: SteelSplitKPlan,
    legacy_fallback,
};

fn ceilDivI32(a: i32, b: i32) i32 {
    return @divTrunc(a + b - 1, b);
}

/// Exact port of `std::min(std::max(2, next_power_of_2(ratio)), 32)` (`matmul.cpp:552`).
fn splitKPartitionsNonNax(ratio: i32) i32 {
    if (ratio <= 2) return 2;
    if (ratio >= 32) return 32;
    const u: u32 = @intCast(ratio);
    const p2 = std.math.ceilPowerOfTwo(u32, u) catch 32;
    return @intCast(@min(p2, 32));
}

/// Stock MLX 0.33.0 route selection for `float32` `M > 1, N > 1` matmul (`matmul.cpp:995-1155`).
pub fn routeMatmulF32(call: MatmulF32Call) MatmulF32Route {
    if (call.m <= 1 or call.n <= 1 or call.k <= 0 or call.batch_size_out <= 0 or call.batch_ndim <= 0) {
        return .legacy_fallback;
    }

    const use_nax = call.supports_nax and call.enable_tf32;
    const devc = call.arch_size;
    const ta_ch: u8 = if (call.transpose_a) 't' else 'n';
    const tb_ch: u8 = if (call.transpose_b) 't' else 'n';

    // Case 1: non-NAX SIMD split-K (`matmul.cpp:1009`)
    if (!use_nax and call.batch_size_out == 1) {
        const tm16: i64 = @divTrunc(@as(i64, call.m) + 15, 16);
        const tn16: i64 = @divTrunc(@as(i64, call.n) + 15, 16);
        const tk16: i32 = @divTrunc(call.k, 16);
        const min_tmn_threshold: i64 = if (devc == 's' or devc == 'd') 2048 else 1024;
        if (tm16 * tn16 <= min_tmn_threshold and tk16 >= 8 and call.k >= @max(call.m, call.n)) {
            const bm: i32 = if (call.m < 40) 16 else 32;
            const bn: i32 = if (call.n < 40) 16 else 32;
            const bk: i32 = 16;
            const wm: i32 = 2;
            const wn: i32 = 2;

            const tm32: i64 = @divTrunc(@as(i64, call.m) + 31, 32);
            const tn32: i64 = @divTrunc(@as(i64, call.n) + 31, 32);
            const ratio_i64 = @divTrunc(@as(i64, tk16), tm32 * tn32);
            const split_k_partitions = splitKPartitionsNonNax(@intCast(@min(ratio_i64, 32)));
            const partition_stride = std.math.mul(i32, call.m, call.n) catch return .legacy_fallback;
            _ = std.math.mul(i32, split_k_partitions, partition_stride) catch return .legacy_fallback;
            const gemm_k_iters = @divTrunc(@divTrunc(call.k, bk), split_k_partitions);
            const partition_size = gemm_k_iters * bk;

            const mn_aligned = (@rem(call.m, bm) == 0) and (@rem(call.n, bn) == 0);
            const k_aligned = (@rem(call.k, bk) == 0);
            const tn = ceilDivI32(call.n, bn);
            const tm = ceilDivI32(call.m, bm);

            const name = KernelName.print(
                "steel_gemm_splitk_{c}{c}_float32_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_MN_{c}aligned_K_{c}aligned",
                .{
                    ta_ch,
                    tb_ch,
                    bm,
                    bn,
                    bk,
                    wm,
                    wn,
                    @as(u8, if (mn_aligned) 't' else 'n'),
                    @as(u8, if (k_aligned) 't' else 'n'),
                },
            );

            return .{ .splitk = .{
                .unit = .kg_ops_steel_gemm_f32,
                .accum_unit = .kg_ops_steel_gemm_f32,
                .math_mode = .mlx_safe,
                .bm = bm,
                .bn = bn,
                .bk = bk,
                .wm = wm,
                .wn = wn,
                .swizzle_log = 0,
                .tiles_n = tn,
                .tiles_m = tm,
                .split_k_partitions = split_k_partitions,
                .split_k_partition_stride = partition_stride,
                .split_k_partition_size = partition_size,
                .gemm_k_iterations_aligned = gemm_k_iters,
                .align_m = mn_aligned,
                .align_n = mn_aligned,
                .use_fn_constants = false,
                .grid = .{ @intCast(tn), @intCast(tm), @intCast(split_k_partitions) },
                .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
                .kernel_name = name,
            } };
        }
    }

    // Case 2 (`steel_gemm_thin_nax`) is skipped for `float32` (`matmul.cpp:1032`).

    // Case 3: NAX split-K (`matmul.cpp:1098-1100`, `steel_gemm_splitk_axpby_nax` :749-862)
    if (use_nax and call.batch_size_out == 1) {
        const max_mn: i64 = @max(call.m, call.n);
        const k64: i64 = call.k;
        if (k64 >= 3 * max_mn or (max_mn <= 1024 and k64 > 2 * max_mn)) {
            var bm: i32 = 128;
            var bn: i32 = 128;
            var bk: i32 = 512;
            var wm: i32 = 4;
            var wn: i32 = 4;
            var part_size: i32 = 4096;

            if (devc == 'd') {
                if (call.m <= 2048 and call.n <= 2048) {
                    bm = 64;
                    bn = 64;
                    wm = 2;
                    wn = 2;
                    part_size = 2048;
                    bk = 256;
                } else if (call.n > call.m) {
                    bm = 128;
                    bn = 64;
                    wm = 4;
                    wn = 2;
                } else {
                    bm = 64;
                    bn = 128;
                    wm = 2;
                    wn = 4;
                }
            }

            if (@divTrunc(@as(i64, call.m) + @as(i64, call.n), 2) < 512 or call.k <= 4096) {
                bm = 64;
                bn = 64;
                bk = 256;
                wm = 2;
                wn = 2;
            }
            if (call.k <= 1024) {
                part_size = @divTrunc(call.k, 2);
            } else if (call.k <= 2048) {
                part_size = 1024;
            } else if (call.k <= 4096) {
                part_size = 2048;
            }
            if (part_size <= 0) return .legacy_fallback;

            const split_k_partitions = ceilDivI32(call.k, part_size);
            const partition_stride = std.math.mul(i32, call.m, call.n) catch return .legacy_fallback;
            _ = std.math.mul(i32, split_k_partitions, partition_stride) catch return .legacy_fallback;
            const bk_iters_per_partition = @divTrunc(part_size, bk);

            const tn = ceilDivI32(call.n, bn);
            const tm = ceilDivI32(call.m, bm);
            const swizzle_log: i32 = if (devc == 'd')
                (if (call.m > call.n) @as(i32, 0) else @as(i32, 1))
            else
                (if (tm <= 3) @as(i32, 0) else @as(i32, 1));
            const tile: i32 = @as(i32, 1) << @intCast(swizzle_log);
            const tm_swizzled = ceilDivI32(tm, tile);
            const tn_swizzled = std.math.mul(i32, tn, tile) catch return .legacy_fallback;
            const tiles_per_part = std.math.mul(i32, tn_swizzled, tm_swizzled) catch return .legacy_fallback;
            const grid_x = std.math.mul(i32, tiles_per_part, split_k_partitions) catch return .legacy_fallback;

            const name = KernelName.print(
                "steel_gemm_splitk_nax_{c}{c}_float32_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
                .{ ta_ch, tb_ch, bm, bn, bk, wm, wn },
            );

            return .{ .splitk_nax = .{
                .unit = .kg_ops_steel_gemm_splitk_f32_nax,
                .accum_unit = .kg_ops_steel_gemm_f32,
                .math_mode = .mlx_safe,
                .bm = bm,
                .bn = bn,
                .bk = bk,
                .wm = wm,
                .wn = wn,
                .swizzle_log = swizzle_log,
                .tiles_n = tn,
                .tiles_m = tm,
                .split_k_partitions = split_k_partitions,
                .split_k_partition_stride = partition_stride,
                .split_k_partition_size = part_size,
                .gemm_k_iterations_aligned = bk_iters_per_partition,
                .align_m = (@rem(call.m, bm) == 0),
                .align_n = (@rem(call.n, bn) == 0),
                .use_fn_constants = true,
                .grid = .{ @intCast(grid_x), 1, 1 },
                .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
                .kernel_name = name,
            } };
        }
    }

    // Regular NAX fused GEMM (`steel_matmul_regular_axpby_nax`, `matmul.cpp:193-330`)
    if (use_nax) {
        var bm: i32 = 128;
        var bn: i32 = 128;
        var bk: i32 = 512;
        var wm: i32 = 4;
        var wn: i32 = 4;

        if (devc == 's' or devc == 'c') {
            bk = if (call.k >= 8192 and @as(i64, call.k) > @as(i64, call.m) + @as(i64, call.n)) 64 else 256;
            bm = 64;
            wm = 2;
        } else if (devc == 'd') {
            if (call.n > call.m) {
                bm = 128;
                bn = 64;
                wm = 4;
                wn = 2;
            } else {
                bm = 64;
                bn = 128;
                wm = 2;
                wn = 4;
            }
        }

        const tn = ceilDivI32(call.n, bn);
        const tm = ceilDivI32(call.m, bm);
        const swizzle_log: i32 = if (devc == 's' or devc == 'c')
            2
        else if (devc == 'd')
            (if (call.m > call.n) @as(i32, 0) else @as(i32, 2))
        else
            (if (tm <= 3) @as(i32, 0) else @as(i32, 1));

        const tile: i32 = @as(i32, 1) << @intCast(swizzle_log);
        const grid_x = std.math.mul(i32, tn, tile) catch return .legacy_fallback;
        const grid_y = ceilDivI32(tm, tile);

        const name = KernelName.print(
            "steel_gemm_fused_nax_{c}{c}_float32_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
            .{ ta_ch, tb_ch, bm, bn, bk, wm, wn },
        );

        return .{ .fused_nax = .{
            .unit = .kg_ops_steel_gemm_f32_nax,
            .math_mode = .mlx_safe,
            .bm = bm,
            .bn = bn,
            .bk = bk,
            .wm = wm,
            .wn = wn,
            .swizzle_log = swizzle_log,
            .tiles_n = tn,
            .tiles_m = tm,
            .has_batch = call.batch_ndim > 1,
            .align_m = (@rem(call.m, bm) == 0),
            .align_n = (@rem(call.n, bn) == 0),
            .align_k = (@rem(call.k, bk) == 0),
            .grid = .{ @intCast(grid_x), @intCast(grid_y), @intCast(call.batch_size_out) },
            .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
            .kernel_name = name,
        } };
    }

    // Regular non-NAX fused GEMM (`steel_matmul_regular_axpby` + `GEMM_TPARAM_MACRO`, `matmul.cpp:82-171, 385-505`)
    var bm: i32 = 64;
    var bn: i32 = 64;
    var bk: i32 = 16;
    var wm: i32 = 2;
    var wn: i32 = 2;

    if (devc == 'g' or devc == 'p') {
        if (!call.transpose_a and call.transpose_b) {
            bm = 64;
            bn = 32;
            bk = 32;
            wm = 2;
            wn = 2;
        }
    } else if (devc == 'd') {
        const total_mn: u64 = @as(u64, @intCast(call.batch_size_out)) * @as(u64, @intCast(call.m)) * @as(u64, @intCast(call.n));
        if (total_mn < (@as(u64, 1) << 20)) {
            if (!call.transpose_a and call.transpose_b) {
                bm = 32;
                bn = 64;
                bk = 16;
                wm = 1;
                wn = 2;
            } else {
                bm = 64;
                bn = 32;
                bk = 32;
                wm = 2;
                wn = 2;
            }
        }
    }

    if (call.m <= 32 and @as(i64, call.batch_size_out) * @as(i64, call.k) * @as(i64, call.n) >= (1 << 18)) {
        bm = 32;
        bn = 32;
        bk = 16;
        wm = 2;
        wn = 2;
    }

    const tn = ceilDivI32(call.n, bn);
    const tm = ceilDivI32(call.m, bm);
    const name = KernelName.print(
        "steel_gemm_fused_{c}{c}_float32_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
        .{ ta_ch, tb_ch, bm, bn, bk, wm, wn },
    );

    return .{ .fused = .{
        .unit = .kg_ops_steel_gemm_f32,
        .math_mode = .mlx_safe,
        .bm = bm,
        .bn = bn,
        .bk = bk,
        .wm = wm,
        .wn = wn,
        .swizzle_log = 0,
        .tiles_n = tn,
        .tiles_m = tm,
        .has_batch = call.batch_ndim > 1,
        .align_m = (@rem(call.m, bm) == 0),
        .align_n = (@rem(call.n, bn) == 0),
        .align_k = (@rem(call.k, bk) == 0),
        .grid = .{ @intCast(tn), @intCast(tm), @intCast(call.batch_size_out) },
        .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
        .kernel_name = name,
    } };
}

const SteelGemmF32Arg = enum { a, b, y_out };
const SteelGemmF32Route = enum { fused, splitk, fused_nax, splitk_nax };
const SteelGemmF32Dims = struct {
    batch: u32,
    m: u32,
    n: u32,
    k: u32,
    lda: u32,
    ldb: u32,
    a_sb: i64,
    b_sb: i64,
    transpose_a: bool,
    transpose_b: bool,
    split_k: u32,
};

const STEEL_FUSED_F32_KERNELS: [13][:0]const u8 = blk: {
    const tnames = [_][]const u8{ "nn", "nt", "tn", "tt" };
    const cfgs = [_][5]i32{
        .{ 64, 64, 16, 2, 2 },
        .{ 32, 32, 16, 2, 2 },
        .{ 64, 32, 32, 2, 2 },
    };
    var out: [13][:0]const u8 = undefined;
    var i: usize = 0;
    for (cfgs) |c| {
        for (tnames) |tn| {
            out[i] = std.fmt.comptimePrint(
                "steel_gemm_fused_{s}_float32_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
                .{ tn, c[0], c[1], c[2], c[3], c[4] },
            );
            i += 1;
        }
    }
    out[i] = "steel_gemm_fused_nt_float32_float32_bm32_bn64_bk16_wm1_wn2";
    break :blk out;
};

const STEEL_SPLITK_F32_KERNELS: [64][:0]const u8 = blk: {
    const tnames = [_][]const u8{ "nn", "nt", "tn", "tt" };
    const shapes = [_][2]i32{ .{ 16, 16 }, .{ 16, 32 }, .{ 32, 16 }, .{ 32, 32 } };
    const flags = [_]u8{ 't', 'n' };
    var out: [64][:0]const u8 = undefined;
    var i: usize = 0;
    for (shapes) |s| {
        for (tnames) |tn| {
            for (flags) |mn_f| {
                for (flags) |k_f| {
                    out[i] = std.fmt.comptimePrint(
                        "steel_gemm_splitk_{s}_float32_float32_bm{d}_bn{d}_bk16_wm2_wn2_MN_{c}aligned_K_{c}aligned",
                        .{ tn, s[0], s[1], mn_f, k_f },
                    );
                    i += 1;
                }
            }
        }
    }
    break :blk out;
};

const STEEL_FUSED_F32_NAX_KERNELS: [20][:0]const u8 = blk: {
    const tnames = [_][]const u8{ "nn", "nt", "tn", "tt" };
    const cfgs = [_][5]i32{
        .{ 128, 128, 512, 4, 4 },
        .{ 64, 128, 256, 2, 4 },
        .{ 64, 128, 64, 2, 4 },
        .{ 128, 64, 512, 4, 2 },
        .{ 64, 128, 512, 2, 4 },
    };
    var out: [20][:0]const u8 = undefined;
    var i: usize = 0;
    for (cfgs) |c| {
        for (tnames) |tn| {
            out[i] = std.fmt.comptimePrint(
                "steel_gemm_fused_nax_{s}_float32_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
                .{ tn, c[0], c[1], c[2], c[3], c[4] },
            );
            i += 1;
        }
    }
    break :blk out;
};

const STEEL_SPLITK_F32_NAX_KERNELS: [16][:0]const u8 = blk: {
    const tnames = [_][]const u8{ "nn", "nt", "tn", "tt" };
    const cfgs = [_][5]i32{
        .{ 64, 64, 256, 2, 2 },
        .{ 128, 128, 512, 4, 4 },
        .{ 128, 64, 512, 4, 2 },
        .{ 64, 128, 512, 2, 4 },
    };
    var out: [16][:0]const u8 = undefined;
    var i: usize = 0;
    for (cfgs) |c| {
        for (tnames) |tn| {
            out[i] = std.fmt.comptimePrint(
                "steel_gemm_splitk_nax_{s}_float32_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
                .{ tn, c[0], c[1], c[2], c[3], c[4] },
            );
            i += 1;
        }
    }
    break :blk out;
};

fn steelGemmF32Dims(
    facts: *const op_contract.Facts(SteelGemmF32Arg),
    d: SteelGemmF32Dims,
) op_contract.Error!op_contract.Need(SteelGemmF32Arg, SteelGemmF32Dims) {
    if (d.batch == 0 or d.m <= 1 or d.n <= 1 or d.k == 0 or d.split_k == 0) return error.InvalidShape;
    const af = facts.get(.a).?;
    const bf = facts.get(.b).?;
    const a_rows = if (d.transpose_a) d.k else d.m;
    const a_cols = if (d.transpose_a) d.m else d.k;
    const b_rows = if (d.transpose_b) d.n else d.k;
    const b_cols = if (d.transpose_b) d.k else d.n;
    try op_contract.checkStridedAccess(af, d.batch, a_rows, a_cols, d.lda, d.a_sb);
    try op_contract.checkStridedAccess(bf, d.batch, b_rows, b_cols, d.ldb, d.b_sb);
    const mn = try op_contract.checkedMulU64(d.m, d.n);
    const out_elems = try op_contract.checkedMulU64(try op_contract.checkedMulU64(d.batch, mn), d.split_k);
    return .{
        .dims = d,
        .elems = .init(.{
            .a = try op_contract.checkedElemCount(af),
            .b = try op_contract.checkedElemCount(bf),
            .y_out = out_elems,
        }),
    };
}

const steel_gemm_f32_contract: op_contract.OpContract(
    SteelGemmF32Arg,
    SteelGemmF32Route,
    SteelGemmF32Dims,
    SteelGemmF32Dims,
) = .{
    .args = .init(.{
        .a = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{
                .fused = .strided,
                .splitk = .strided,
                .fused_nax = .strided,
                .splitk_nax = .strided,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .b = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{
                .fused = .strided,
                .splitk = .strided,
                .fused_nax = .strided,
                .splitk_nax = .strided,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .y_out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{
                .fused = .row_contiguous,
                .splitk = .row_contiguous,
                .fused_nax = .row_contiguous,
                .splitk_nax = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .fused = &STEEL_FUSED_F32_KERNELS,
        .splitk = &STEEL_SPLITK_F32_KERNELS,
        .fused_nax = &STEEL_FUSED_F32_NAX_KERNELS,
        .splitk_nax = &STEEL_SPLITK_F32_NAX_KERNELS,
    }),
    .dims = steelGemmF32Dims,
};

const SteelSplitKAccumF32Arg = enum { partials, y_out };
const SteelSplitKAccumF32Route = enum { accum_f32 };
const SteelSplitKAccumF32Dims = struct { m: u32, n: u32, split_k: u32 };
const STEEL_SPLITK_ACCUM_F32_KERNEL: [:0]const u8 = "steel_gemm_splitk_accum_float32_float32";

fn steelSplitKAccumF32Dims(
    facts: *const op_contract.Facts(SteelSplitKAccumF32Arg),
    d: SteelSplitKAccumF32Dims,
) op_contract.Error!op_contract.Need(SteelSplitKAccumF32Arg, SteelSplitKAccumF32Dims) {
    _ = facts;
    if (d.m <= 1 or d.n <= 1 or d.split_k < 2) return error.InvalidShape;
    const mn = try op_contract.checkedMulU64(d.m, d.n);
    return .{
        .dims = d,
        .elems = .init(.{
            .partials = try op_contract.checkedMulU64(mn, d.split_k),
            .y_out = mn,
        }),
    };
}

const steel_splitk_accum_f32_contract: op_contract.OpContract(
    SteelSplitKAccumF32Arg,
    SteelSplitKAccumF32Route,
    SteelSplitKAccumF32Dims,
    SteelSplitKAccumF32Dims,
) = .{
    .args = .init(.{
        .partials = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .accum_f32 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .y_out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .accum_f32 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{ .accum_f32 = &.{STEEL_SPLITK_ACCUM_F32_KERNEL} }),
    .dims = steelSplitKAccumF32Dims,
};

fn getBlockDims2d(dim0: u32, dim1: u32, max_threads: u32) [3]u32 {
    var bx: u32 = 1;
    var by: u32 = 1;
    const limit: u32 = @min(max_threads, 1024);
    while (true) {
        const prev = bx * by;
        if (dim0 >= bx * 2 and (bx * 2) * by <= limit) bx *= 2;
        if (dim1 >= by * 2 and bx * (by * 2) <= limit) by *= 2;
        if (bx * by == prev) break;
    }
    return .{ bx, by, 1 };
}

pub const MatmulF32EncodeArgs = struct {
    batch: u32,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    transpose_a: bool,
    transpose_b: bool,
};

/// Encodes stock MLX 0.33.0 `float32` `M > 1, N > 1` steel GEMM (fused or split-K, NAX or non-NAX).
pub fn encodeMatmulF32(
    ctx: *root.Context,
    enc: *ext.Encoder,
    route: MatmulF32Route,
    a: ext.Tensor,
    b: ext.Tensor,
    partials_opt: ?ext.Tensor,
    y_out: ext.Tensor,
    args: MatmulF32EncodeArgs,
) ext.Error!void {
    if (args.m <= 1 or args.n <= 1 or args.k <= 0 or args.lda < 0 or args.ldb < 0 or args.batch == 0) {
        return error.InvalidShape;
    }
    const m_u: u32 = @intCast(args.m);
    const n_u: u32 = @intCast(args.n);
    const k_u: u32 = @intCast(args.k);
    const lda_u: u32 = @intCast(args.lda);
    const ldb_u: u32 = @intCast(args.ldb);

    switch (route) {
        .fused, .fused_nax => |plan| {
            if (plan.has_batch) return error.UnsupportedOperation;
            const contract_route: SteelGemmF32Route = if (route == .fused_nax) .fused_nax else .fused;
            const facts: op_contract.Facts(SteelGemmF32Arg) = .init(.{
                .a = a.facts(),
                .b = b.facts(),
                .y_out = y_out.facts(),
            });
            const v = try op_contract.validate(&steel_gemm_f32_contract, contract_route, &facts, .{
                .batch = args.batch,
                .m = m_u,
                .n = n_u,
                .k = k_u,
                .lda = lda_u,
                .ldb = ldb_u,
                .a_sb = args.a_batch_stride,
                .b_sb = args.b_batch_stride,
                .transpose_a = args.transpose_a,
                .transpose_b = args.transpose_b,
                .split_k = 1,
            });
            const ticket = v.ticket();
            const fc = plan.fnConstants();
            const pso = try ctx.pipelines.getOrCompileStaticFc(
                ctx.dev,
                .msl,
                metal_units.get(plan.unit).source,
                plan.kernel_name.sliceZ(),
                plan.math_mode,
                &fc,
            );
            const params: GemmParams = .{
                .M = args.m,
                .N = args.n,
                .K = args.k,
                .lda = args.lda,
                .ldb = args.ldb,
                .ldd = args.n,
                .tiles_n = plan.tiles_n,
                .tiles_m = plan.tiles_m,
                .batch_stride_a = args.a_batch_stride,
                .batch_stride_b = args.b_batch_stride,
                .batch_stride_d = @as(i64, args.m) * @as(i64, args.n),
                .swizzle_log = plan.swizzle_log,
                .gemm_k_iterations_aligned = @divTrunc(args.k, plan.bk),
                .batch_ndim = 1,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(a, 0);
            try enc.setTensorReadOnly(b, 1);
            try enc.setTensor(y_out, 3);
            try enc.setValue(GemmParams, &params, 4);
            try enc.launchThreadgroups(ticket, plan.grid, plan.group_dims);
        },
        .splitk, .splitk_nax => |plan| {
            const partials = partials_opt orelse return error.InvalidShape;
            const contract_route: SteelGemmF32Route = if (route == .splitk_nax) .splitk_nax else .splitk;
            const split_k_u: u32 = @intCast(plan.split_k_partitions);
            const facts: op_contract.Facts(SteelGemmF32Arg) = .init(.{
                .a = a.facts(),
                .b = b.facts(),
                .y_out = partials.facts(),
            });
            // Validate and compile both passes before binding or launching pass 1 so any error
            // leaves the encoder untouched.
            const v = try op_contract.validate(&steel_gemm_f32_contract, contract_route, &facts, .{
                .batch = 1,
                .m = m_u,
                .n = n_u,
                .k = k_u,
                .lda = lda_u,
                .ldb = ldb_u,
                .a_sb = 0,
                .b_sb = 0,
                .transpose_a = args.transpose_a,
                .transpose_b = args.transpose_b,
                .split_k = split_k_u,
            });
            const accum_facts: op_contract.Facts(SteelSplitKAccumF32Arg) = .init(.{
                .partials = partials.facts(),
                .y_out = y_out.facts(),
            });
            const accum_v = try op_contract.validate(&steel_splitk_accum_f32_contract, .accum_f32, &accum_facts, .{
                .m = m_u,
                .n = n_u,
                .split_k = split_k_u,
            });
            const ticket = v.ticket();
            const accum_ticket = accum_v.ticket();
            const fc = plan.fnConstants();
            const pso = try ctx.pipelines.getOrCompileStaticFc(
                ctx.dev,
                .msl,
                metal_units.get(plan.unit).source,
                plan.kernel_name.sliceZ(),
                plan.math_mode,
                &fc,
            );
            const accum_pso = try ctx.pipelines.getOrCompileStaticFc(
                ctx.dev,
                .msl,
                metal_units.get(plan.accum_unit).source,
                STEEL_SPLITK_ACCUM_F32_KERNEL,
                plan.math_mode,
                &.none,
            );
            const params: GemmSplitKParams = .{
                .M = args.m,
                .N = args.n,
                .K = args.k,
                .lda = args.lda,
                .ldb = args.ldb,
                .ldc = args.n,
                .tiles_n = plan.tiles_n,
                .tiles_m = plan.tiles_m,
                .split_k_partitions = plan.split_k_partitions,
                .split_k_partition_stride = plan.split_k_partition_stride,
                .split_k_partition_size = plan.split_k_partition_size,
                .swizzle_log = plan.swizzle_log,
                .gemm_k_iterations_aligned = plan.gemm_k_iterations_aligned,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(a, 0);
            try enc.setTensorReadOnly(b, 1);
            try enc.setTensor(partials, 2);
            try enc.setValue(GemmSplitKParams, &params, 3);
            try enc.launchThreadgroups(ticket, plan.grid, plan.group_dims);

            enc.memoryBarrierBuffers();

            try enc.bindPipeline(accum_ticket, accum_pso);
            try enc.setTensorReadOnly(partials, 0);
            try enc.setTensor(y_out, 1);
            try enc.setValue(i32, &plan.split_k_partitions, 2);
            try enc.setValue(i32, &plan.split_k_partition_stride, 3);
            try enc.setValue(i32, &args.n, 4);
            const accum_grid: [3]u32 = .{ n_u, m_u, 1 };
            try enc.launchThreads(accum_ticket, accum_grid, getBlockDims2d(n_u, m_u, accum_pso.max_tg_threads));
        },
        .legacy_fallback => return error.UnsupportedOperation,
    }
}
