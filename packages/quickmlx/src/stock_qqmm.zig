// SPDX-License-Identifier: Apache-2.0
//! The one owner of `qqmm` and `gather_qqmm`: MLX 0.33.0's `QQMatmul::eval_gpu`
//! (`mlx/backend/metal/quantized.cpp:2838-2938`) and `GatherQQMM::eval_gpu` (`:2940-3064`),
//! plus their `fp_quantize` and `fp_quantize_dequantize` pre-passes (`:235-404`).
//!
//! Every kernel comes from MLX 0.33.0's whole-file vendored units (`.mlx_stock`):
//! - `.kg_ops_mlx_all_fp_quantized`
//! - `.kg_ops_mlx_all_fp_quantized_nax`
//! - `.kg_ops_mlx_all_steel_gemm_splitk` (`steel_gemm_splitk_accum_*`)
//! - `.kg_ops_mlx_gather_mm_offsets` (`gather_mm_offsets`)

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const stock_kernel = @import("stock_kernel.zig");
const stock_route = @import("stock_route.zig");

pub const FloatDType = stock_route.FloatDType;
pub const KernelName = stock_route.KernelName;
const ceilDiv = root.types.ceilDiv;

fn qmvFastKAlignment(bits: u32) u32 {
    const pack_factor: u32 = switch (bits) {
        1, 2, 4, 8 => 32 / bits,
        else => 8,
    };
    const k_mult: u32 = if (bits == 2) 1 else 2;
    return pack_factor * k_mult * 32;
}

fn getQmvBatchLimit(k: u32, n: u32, arch_gen: u32, arch_size: u8) u32 {
    if (arch_gen >= 17 and arch_size != 'd') {
        if (k <= 2048 and n <= 2048) return 33;
        if (k <= 4096 and n <= 4096) return 25;
        return 13;
    }
    if (arch_gen >= 15 and arch_size != 'd') {
        if (k <= 2048 and n <= 2048) return 13;
        if (k <= 4096 and n <= 4096) return 15;
        return 13;
    }
    if (arch_gen >= 13) {
        if (arch_size == 'd') {
            if (k <= 2048 and n <= 2048) return 32;
            if (k <= 4096 and n <= 4096) return 18;
            return 12;
        }
        if (k <= 2048 and n <= 2048) return 14;
        if (k <= 4096 and n <= 4096) return 10;
        return if (arch_gen == 13 and arch_size == 's') 7 else 6;
    }
    if (arch_size == 'd') {
        if (k <= 2048 and n <= 2048) return 32;
        if (k <= 4096 and n <= 4096) return 18;
        return 12;
    }
    if (k <= 2048 and n <= 2048) return 18;
    if (k <= 4096 and n <= 4096) return 12;
    return 10;
}

fn getBlockDims2d(dim0: u32, dim1: u32, max_threads: u32) [3]u32 {
    var pow2: u32 = 10;
    while (pow2 > 0 and (@as(u32, 1) << @intCast(pow2)) > max_threads) : (pow2 -= 1) {}
    var b0: u32 = 1;
    var b1: u32 = 1;
    var rem: u32 = @as(u32, 1) << @intCast(pow2);
    while (rem > 1 and (b0 < dim0 or b1 < dim1)) {
        if (b0 < dim0 and (b0 <= b1 or b1 >= dim1)) {
            b0 *= 2;
            rem /= 2;
        } else if (b1 < dim1) {
            b1 *= 2;
            rem /= 2;
        } else break;
    }
    return .{ @min(b0, dim0), @min(b1, dim1), 1 };
}

pub const Mode = enum {
    mxfp4,
    mxfp8,
    nvfp4,
    pub fn parse(name: []const u8) ?Mode {
        if (std.mem.eql(u8, name, "mxfp4")) return .mxfp4;
        if (std.mem.eql(u8, name, "mxfp8")) return .mxfp8;
        if (std.mem.eql(u8, name, "nvfp4")) return .nvfp4;
        return null;
    }

    pub fn groupSize(self: Mode) u32 {
        return switch (self) {
            .nvfp4 => 16,
            .mxfp4, .mxfp8 => 32,
        };
    }

    pub fn bits(self: Mode) u32 {
        return switch (self) {
            .mxfp8 => 8,
            .mxfp4, .nvfp4 => 4,
        };
    }
};

const FLOATS = op_contract.DTypeSet.fromSlice(&.{ .float16, .bfloat16, .float32 });

/// All 12 `(mode, dtype, group_size, bits, hgs)` specializations in `fp_quantized{,_nax}.metal`.
const FP_SPECS: [12][2][]const u8 = blk: {
    var out: [12][2][]const u8 = undefined;
    var i: usize = 0;
    for ([_][]const u8{ "float", "float16_t", "bfloat16_t" }) |t| {
        for ([_][2][]const u8{
            .{ "mxfp4", "32_b_4_hgs_0" },
            .{ "mxfp8", "32_b_8_hgs_0" },
            .{ "nvfp4", "16_b_4_hgs_0" },
            .{ "nvfp4", "16_b_4_hgs_1" },
        }) |fp| {
            out[i] = .{ fp[0], t ++ "_gs_" ++ fp[1] };
            i += 1;
        }
    }
    break :blk out;
};

fn fpKernelNames(comptime forms: []const [2][]const u8) *const [FP_SPECS.len * forms.len][:0]const u8 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        var out: [FP_SPECS.len * forms.len][:0]const u8 = undefined;
        for (FP_SPECS, 0..) |s, i| {
            for (forms, 0..) |f, j| out[i * forms.len + j] = std.fmt.comptimePrint("{s}{s}{s}{s}", .{ s[0], f[0], s[1], f[1] });
        }
        const final = out;
        return &final;
    }
}

fn fpQuadKernelNames() *const [18][:0]const u8 {
    comptime {
        @setEvalBranchQuota(200_000);
        var out: [18][:0]const u8 = undefined;
        var idx: usize = 0;
        for ([_][]const u8{ "float", "float16_t", "bfloat16_t" }) |t| {
            for ([_][2][]const u8{
                .{ "mxfp4", "32_b_4" },
                .{ "mxfp8", "32_b_8" },
                .{ "nvfp4", "16_b_4" },
            }) |fp| {
                for ([_][]const u8{ "64", "128" }) |d| {
                    out[idx] = std.fmt.comptimePrint("{s}_qmv_quad_{s}_gs_{s}_d_{s}_batch_0", .{ fp[0], t, fp[1], d });
                    idx += 1;
                }
            }
        }
        const final = out;
        return &final;
    }
}

fn fpQmm64KernelNames() *const [10][:0]const u8 {
    comptime {
        const list = [_][:0]const u8{
            "mxfp4_qmm_t_float16_t_gs_32_b_4_hgs_0_alN_0_batch_0_bm_64_bn_64",
            "mxfp4_qmm_t_float16_t_gs_32_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64",
            "nvfp4_qmm_t_float16_t_gs_16_b_4_hgs_0_alN_0_batch_0_bm_64_bn_64",
            "nvfp4_qmm_t_float16_t_gs_16_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64",
            "nvfp4_qmm_t_float16_t_gs_16_b_4_hgs_1_alN_0_batch_0_bm_64_bn_64",
            "nvfp4_qmm_t_float16_t_gs_16_b_4_hgs_1_alN_1_batch_0_bm_64_bn_64",
            "nvfp4_qmm_t_bfloat16_t_gs_16_b_4_hgs_0_alN_0_batch_0_bm_64_bn_64",
            "nvfp4_qmm_t_bfloat16_t_gs_16_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64",
            "nvfp4_qmm_t_bfloat16_t_gs_16_b_4_hgs_1_alN_0_batch_0_bm_64_bn_64",
            "nvfp4_qmm_t_bfloat16_t_gs_16_b_4_hgs_1_alN_1_batch_0_bm_64_bn_64",
        };
        return &list;
    }
}

fn fpQmvFastNarrowKernelNames() *const [12][:0]const u8 {
    comptime {
        var out: [12][:0]const u8 = undefined;
        var idx: usize = 0;
        for ([_][]const u8{ "float", "float16_t", "bfloat16_t" }) |t| {
            for ([_][]const u8{ "0", "1" }) |hgs| {
                for ([_][]const u8{ "0", "1" }) |pr| {
                    out[idx] = std.fmt.comptimePrint("nvfp4_qmv_fast_{s}_gs_16_b_4_hgs_{s}_batch_0_pr_{s}_r_2", .{ t, hgs, pr });
                    idx += 1;
                }
            }
        }
        const final = out;
        return &final;
    }
}

fn fpQmmNaxStagedKernelNames(comptime op: []const u8) *const [8][:0]const u8 {
    comptime {
        var out: [8][:0]const u8 = undefined;
        var idx: usize = 0;
        for ([_][]const u8{ "float16_t", "bfloat16_t" }) |t| {
            for ([_][2][]const u8{
                .{ "mxfp4", "32_b_4_hgs_0" },
                .{ "mxfp8", "32_b_8_hgs_0" },
                .{ "nvfp4", "16_b_4_hgs_0" },
                .{ "nvfp4", "16_b_4_hgs_1" },
            }) |fp| {
                out[idx] = std.fmt.comptimePrint("{s}_{s}_{s}_gs_{s}_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .{ fp[0], op, t, fp[1] });
                idx += 1;
            }
        }
        const final = out;
        return &final;
    }
}

// ── Pre-passes: `fp_quantize` and `fp_quantize_dequantize` ───────────────────

const FpQuantArg = enum { in, global_scale, out_w, out_scales };
const FpQuantRoute = enum { quant };
const FpQuantDims = struct { rows: u32, k: u32, mode: Mode, dtype: FloatDType, has_global_scale: bool };

fn fpQuantArg(role: op_contract.OperandRole, required: bool, dtypes: op_contract.DTypeSet) op_contract.ArgContract(FpQuantRoute) {
    return .{
        .role = role,
        .required = required,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = .exact,
        .in_place_with = null,
    };
}

pub const fp_quant_contract: op_contract.OpContract(FpQuantArg, FpQuantRoute, FpQuantDims, FpQuantDims) = .{
    .args = .init(.{
        .in = fpQuantArg(.buffer_ro, true, FLOATS),
        .global_scale = fpQuantArg(.buffer_ro, false, .only(.float32)),
        .out_w = fpQuantArg(.buffer_wo, true, .only(.uint32)),
        .out_scales = fpQuantArg(.buffer_wo, true, .only(.uint8)),
    }),
    .kernels = .init(.{ .quant = fpKernelNames(&.{.{ "_quantize_", "" }}) }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(FpQuantArg), d: FpQuantDims) op_contract.Error!op_contract.Need(FpQuantArg, FpQuantDims) {
            const mul = op_contract.checkedMulU64;
            if (d.rows == 0 or d.k == 0 or d.k % d.mode.groupSize() != 0) return error.InvalidShape;
            if (facts.get(.in).?.dtype != d.dtype.toDType()) return error.InvalidDType;
            if ((facts.get(.global_scale) != null) != d.has_global_scale) return error.InvalidShape;
            if (d.has_global_scale and d.mode != .nvfp4) return error.InvalidShape;
            const pack: u32 = 32 / d.mode.bits();
            return .{
                .dims = d,
                .elems = .init(.{
                    .in = try mul(d.rows, d.k),
                    .global_scale = 1,
                    .out_w = try mul(d.rows, d.k / pack),
                    .out_scales = try mul(d.rows, d.k / d.mode.groupSize()),
                }),
            };
        }
    }.check,
};

/// Verbatim Stock MLX 0.33.0 `quantize_impl` (`quantized.cpp:235-305`) for FP modes,
/// using whole-file `.kg_ops_mlx_all_fp_quantized`.
pub fn encodeFpQuantize(
    ctx: *root.Context,
    enc: *ext.Encoder,
    mode: Mode,
    dtype: FloatDType,
    w: ext.Tensor,
    global_scale: ?ext.Tensor,
    out_w: ext.Tensor,
    out_scales: ext.Tensor,
    rows: u32,
    k: u32,
) ext.Error!void {
    const has_gs = global_scale != null;
    const facts: op_contract.Facts(FpQuantArg) = .init(.{
        .in = w.facts(),
        .global_scale = if (global_scale) |g| g.facts() else null,
        .out_w = out_w.facts(),
        .out_scales = out_scales.facts(),
    });
    const v = try op_contract.validate(&fp_quant_contract, .quant, &facts, .{
        .rows = rows,
        .k = k,
        .mode = mode,
        .dtype = dtype,
        .has_global_scale = has_gs,
    });
    const kname = KernelName.print("{s}_quantize_{s}_gs_{d}_b_{d}_hgs_{d}", .{
        @tagName(mode),
        dtype.typeString(),
        mode.groupSize(),
        mode.bits(),
        @intFromBool(has_gs),
    });
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_all_fp_quantized).source,
        kname.sliceZ(),
        .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(w, 0);
    try enc.setTensor(out_w, 1);
    try enc.setTensor(out_scales, 2);
    if (global_scale) |g| try enc.setTensorReadOnly(g, 3);
    const total: u64 = @as(u64, rows) * @as(u64, k);
    if (total <= std.math.maxInt(u32)) {
        const nt: u32 = @intCast(total);
        try enc.launchThreads(v.ticket(), .{ nt, 1, 1 }, .{ @min(pso.maxTotalThreadsPerThreadgroup(), nt), 1, 1 });
    } else {
        try enc.launchThreads(v.ticket(), .{ k, rows, 1 }, .{ @min(pso.maxTotalThreadsPerThreadgroup(), k), 1, 1 });
    }
}

const FpQdqArg = enum { in, global_scale, out };
const FpQdqRoute = enum { qdq };

fn fpQdqArg(role: op_contract.OperandRole, required: bool, dtypes: op_contract.DTypeSet) op_contract.ArgContract(FpQdqRoute) {
    return .{
        .role = role,
        .required = required,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = .exact,
        .in_place_with = null,
    };
}

pub const fp_qdq_contract: op_contract.OpContract(FpQdqArg, FpQdqRoute, FpQuantDims, FpQuantDims) = .{
    .args = .init(.{
        .in = fpQdqArg(.buffer_ro, true, FLOATS),
        .global_scale = fpQdqArg(.buffer_ro, false, .only(.float32)),
        .out = fpQdqArg(.buffer_wo, true, FLOATS),
    }),
    .kernels = .init(.{ .qdq = fpKernelNames(&.{.{ "_quantize_dequantize_", "" }}) }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(FpQdqArg), d: FpQuantDims) op_contract.Error!op_contract.Need(FpQdqArg, FpQuantDims) {
            const mul = op_contract.checkedMulU64;
            if (d.rows == 0 or d.k == 0 or d.k % d.mode.groupSize() != 0) return error.InvalidShape;
            if (facts.get(.in).?.dtype != d.dtype.toDType() or facts.get(.out).?.dtype != d.dtype.toDType()) return error.InvalidDType;
            if ((facts.get(.global_scale) != null) != d.has_global_scale) return error.InvalidShape;
            if (d.has_global_scale and d.mode != .nvfp4) return error.InvalidShape;
            const total = try mul(d.rows, d.k);
            return .{
                .dims = d,
                .elems = .init(.{ .in = total, .global_scale = 1, .out = total }),
            };
        }
    }.check,
};

/// Verbatim Stock MLX 0.33.0 `fp_quantize_dequantize` (`quantized.cpp:340-383`),
/// using whole-file `.kg_ops_mlx_all_fp_quantized`.
pub fn encodeFpQuantizeDequantize(
    ctx: *root.Context,
    enc: *ext.Encoder,
    mode: Mode,
    dtype: FloatDType,
    x: ext.Tensor,
    global_scale: ?ext.Tensor,
    out: ext.Tensor,
    rows: u32,
    k: u32,
) ext.Error!void {
    const has_gs = global_scale != null;
    const facts: op_contract.Facts(FpQdqArg) = .init(.{
        .in = x.facts(),
        .global_scale = if (global_scale) |g| g.facts() else null,
        .out = out.facts(),
    });
    const v = try op_contract.validate(&fp_qdq_contract, .qdq, &facts, .{
        .rows = rows,
        .k = k,
        .mode = mode,
        .dtype = dtype,
        .has_global_scale = has_gs,
    });
    const kname = KernelName.print("{s}_quantize_dequantize_{s}_gs_{d}_b_{d}_hgs_{d}", .{
        @tagName(mode),
        dtype.typeString(),
        mode.groupSize(),
        mode.bits(),
        @intFromBool(has_gs),
    });
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_all_fp_quantized).source,
        kname.sliceZ(),
        .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(x, 0);
    if (global_scale) |g| try enc.setTensorReadOnly(g, 1);
    try enc.setTensor(out, 2);
    const total: u64 = @as(u64, rows) * @as(u64, k);
    if (total <= std.math.maxInt(u32)) {
        const nt: u32 = @intCast(total);
        try enc.launchThreads(v.ticket(), .{ nt, 1, 1 }, .{ @min(pso.maxTotalThreadsPerThreadgroup(), nt), 1, 1 });
    } else {
        try enc.launchThreads(v.ticket(), .{ k, rows, 1 }, .{ @min(pso.maxTotalThreadsPerThreadgroup(), k), 1, 1 });
    }
}

// ── `QQMatmul::eval_gpu` (`quantized.cpp:2838-2938`) ─────────────────────────

pub const QqmmCall = struct {
    mode: Mode,
    dtype: FloatDType,
    w_quantized: bool,
    has_global_scale: bool,
    m: u32,
    n: u32,
    k: u32,
    x_offset: u64,
    w_offset: u64,
    scales_offset: u64,
    supports_nax: bool,
    enable_tf32: bool,
    arch_gen: u32,
    arch_size: u8,
    gpu_cores: u32,
};

pub const QqmmPath = enum {
    qmv_quad,
    qmv_wide,
    qmv,
    qmv_mma,
    qmv_nax,
    qmm_t,
    qmm_t_nax,
    qmm_t_splitk,
    qmm_t_nax_splitk,
};

pub const QqmmPlan = struct {
    call: QqmmCall,
    path: QqmmPath,
    use_nax: bool,
    split_k: u32 = 1,
    takes_m: bool = false,
    has_third_slot: bool = true,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    pub fn unit(self: *const QqmmPlan) metal_units.UnitId {
        return if (self.use_nax) .kg_ops_mlx_all_fp_quantized_nax else .kg_ops_mlx_all_fp_quantized;
    }

    pub fn scratchElems(self: *const QqmmPlan) ext.Error!u64 {
        if (self.split_k <= 1) return 0;
        const mn = std.math.mul(u64, self.call.m, self.call.n) catch return ext.Error.InvalidShape;
        return std.math.mul(u64, mn, self.split_k) catch return ext.Error.InvalidShape;
    }
};

fn useQmvMmaFp(c: QqmmCall) bool {
    if (c.m < 6 or c.m > 16 or c.k % 128 != 0) return false;
    const x_align: u64 = 8 * @as(u64, @intCast(c.dtype.toDType().byteSize()));
    if (c.x_offset % x_align != 0 or c.w_offset % 16 != 0 or c.scales_offset % 2 != 0) return false;
    if (c.supports_nax) {
        const nvfp4_wide = (c.mode == .nvfp4) and (c.m < 8 or (c.m < 12 and @as(u64, c.m) * c.n < 16384));
        const min_size: u32 = if (nvfp4_wide) 2048 else 1024;
        return (c.enable_tf32 or c.dtype != .float32) and c.n >= min_size and c.k >= min_size and c.n % 32 == 0;
    }
    if (c.arch_size == 'd') return c.n >= 4096 and c.k >= 4096 and c.n % 16 == 0;
    return c.n >= 512 and c.k >= 512 and @as(u64, c.n) * c.k >= (@as(u64, 1) << 22) and c.n % 16 == 0;
}

fn useQmmNaxSplitK(c: QqmmCall) bool {
    const gs = c.mode.groupSize();
    if (!c.supports_nax or (c.dtype == .float32 and !c.enable_tf32) or c.n % 64 != 0 or c.k % 64 != 0 or c.k % gs != 0) return false;
    const bm: u32 = if (c.m <= 32) 32 else 64;
    const tiles: u64 = @as(u64, c.n / 64) * ceilDiv(c.m, bm);
    const k_align: u32 = @max(64, gs);
    return tiles * 2 <= 256 and c.k % (2 * k_align) == 0;
}

fn qmmNaxKPartitions(c: QqmmCall) u32 {
    const tiles: u64 = @as(u64, c.n / 64) * ceilDiv(c.m, 64);
    const k_align: u32 = @max(64, c.mode.groupSize());
    const max_tgs: u64 = if (c.gpu_cores > 0)
        @min(@as(u64, 256), 6 * @as(u64, c.gpu_cores) * @max(c.k, 2048) / 2048)
    else
        256;
    var split_k: u32 = 1;
    while (split_k < 4 and tiles * split_k * 2 <= max_tgs and c.k % (split_k * 2 * k_align) == 0 and c.k / (split_k * 2) >= 256) {
        split_k *= 2;
    }
    return split_k;
}

fn useQmmTNaxStaged(c: QqmmCall, aligned_n: bool) bool {
    return aligned_n and (c.dtype == .float16 or c.dtype == .bfloat16) and (c.x_offset % 8 == 0);
}

fn useFp4HalfLoader(c: QqmmCall) bool {
    return c.mode.bits() == 4 and (c.dtype == .float16 or (c.dtype == .bfloat16 and c.mode == .nvfp4));
}

fn planQmvMma(c: QqmmCall) QqmmPlan {
    const mode = @tagName(c.mode);
    const t = c.dtype.typeString();
    const gs = c.mode.groupSize();
    const b = c.mode.bits();
    const hgs = @intFromBool(c.has_global_scale);
    if (c.supports_nax) {
        return .{
            .call = c,
            .path = .qmv_nax,
            .use_nax = true,
            .takes_m = true,
            .grid = .{ c.n / 32, 1, 1 },
            .group_dims = .{ 32, 8, 1 },
            .kernel_name = KernelName.print("{s}_qmv_nax_{s}_gs_{d}_b_{d}_hgs_{d}_wk_8_bn_32", .{ mode, t, gs, b, hgs }),
        };
    }
    const wk: u32 = if (c.arch_gen >= 15) 8 else 4;
    const tm: u32 = if (c.m > 8) 2 else 1;
    return .{
        .call = c,
        .path = .qmv_mma,
        .use_nax = false,
        .takes_m = true,
        .grid = .{ c.n / 16, 1, 1 },
        .group_dims = .{ 32, wk, 1 },
        .kernel_name = KernelName.print("{s}_qmv_mma_{s}_gs_{d}_b_{d}_hgs_{d}_wk_{d}_bn_16_tm_{d}", .{ mode, t, gs, b, hgs, wk, tm }),
    };
}

fn planQmmNax(c: QqmmCall) QqmmPlan {
    const mode = @tagName(c.mode);
    const t = c.dtype.typeString();
    const gs = c.mode.groupSize();
    const b = c.mode.bits();
    const hgs = @intFromBool(c.has_global_scale);
    const aligned_n = (c.n % 64) == 0;
    const staged = useQmmTNaxStaged(c, aligned_n);
    const bm: u32 = if (staged) 64 else if (c.m <= 32) 32 else 64;
    const wm: u32 = if (staged) 4 else 2;
    const wn: u32 = if (staged) 1 else 2;
    const group_dims: [3]u32 = if (staged) .{ 32 * wm, 1, 1 } else .{ 32, wn, wm };
    return .{
        .call = c,
        .path = .qmm_t_nax,
        .use_nax = true,
        .takes_m = true,
        .grid = .{ ceilDiv(c.n, 64), ceilDiv(c.m, bm), 1 },
        .group_dims = group_dims,
        .kernel_name = KernelName.print("{s}_qmm_t_nax_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_0_bm_{d}_bn_64_wm_{d}_wn_{d}", .{
            mode, t, gs, b, hgs, @intFromBool(aligned_n), bm, wm, wn,
        }),
    };
}

fn planQmm(c: QqmmCall) QqmmPlan {
    if (c.supports_nax and c.k % 64 == 0 and (c.enable_tf32 or c.dtype != .float32)) {
        return planQmmNax(c);
    }
    const mode = @tagName(c.mode);
    const t = c.dtype.typeString();
    const gs = c.mode.groupSize();
    const b = c.mode.bits();
    const hgs = @intFromBool(c.has_global_scale);
    var tile: u32 = 32;
    if (useFp4HalfLoader(c)) {
        const ultra = c.arch_size == 'd';
        const pad_free = (ceilDiv(c.m, 32) % 2) == 0;
        const pad_ok = c.m > (if (c.arch_gen < 15 and !ultra) @as(u32, 256) else @as(u32, 2048));
        const tgs_64: u64 = @as(u64, ceilDiv(c.n, 64)) * ceilDiv(c.m, 64);
        const min_tgs_64: u64 = if (ultra) 1024 else 160;
        if ((pad_free or pad_ok) and tgs_64 >= min_tgs_64) tile = 64;
    }
    const aligned_n = (c.n % tile) == 0;
    return .{
        .call = c,
        .path = .qmm_t,
        .use_nax = false,
        .takes_m = true,
        .grid = .{ ceilDiv(c.n, tile), ceilDiv(c.m, tile), 1 },
        .group_dims = .{ 32, 2, 2 },
        .kernel_name = KernelName.print("{s}_qmm_t_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_0_bm_{d}_bn_{d}", .{
            mode, t, gs, b, hgs, @intFromBool(aligned_n), tile, tile,
        }),
    };
}

fn planQmmSplitKNax(c: QqmmCall) QqmmPlan {
    const split_k = qmmNaxKPartitions(c);
    if (split_k <= 1) return planQmmNax(c);
    const mode = @tagName(c.mode);
    const t = c.dtype.typeString();
    const gs = c.mode.groupSize();
    const b = c.mode.bits();
    const hgs = @intFromBool(c.has_global_scale);
    const staged = useQmmTNaxStaged(c, true);
    const bm: u32 = if (staged) 64 else if (c.m <= 32) 32 else 64;
    const wm: u32 = if (staged) 4 else 2;
    const wn: u32 = if (staged) 1 else 2;
    const group_dims: [3]u32 = if (staged) .{ 32 * wm, 1, 1 } else .{ 32, wn, wm };
    return .{
        .call = c,
        .path = .qmm_t_nax_splitk,
        .use_nax = true,
        .split_k = split_k,
        .takes_m = true,
        .grid = .{ c.n / 64, ceilDiv(c.m, bm), split_k },
        .group_dims = group_dims,
        .kernel_name = KernelName.print("{s}_qmm_t_nax_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_alN_1_batch_0_bm_{d}_bn_64_wm_{d}_wn_{d}", .{
            mode, t, gs, b, hgs, bm, wm, wn,
        }),
    };
}

fn planQmmSplitK(c: QqmmCall) QqmmPlan {
    if (useQmmNaxSplitK(c)) return planQmmSplitKNax(c);
    const n_tiles = ceilDiv(c.n, 32);
    const m_tiles = ceilDiv(c.m, 32);
    const current_tgs: u64 = @as(u64, n_tiles) * m_tiles;
    var split_k: u32 = @intCast(@max(@as(u64, 1), 512 / current_tgs));
    const k_align: u32 = @max(c.mode.groupSize(), 32);
    split_k = @min(split_k, c.k / k_align);
    while (split_k > 1 and (c.k % (split_k * k_align) != 0)) {
        split_k -= 1;
    }
    if (split_k <= 1) return planQmm(c);
    const aligned_n = (c.n % 32) == 0;
    return .{
        .call = c,
        .path = .qmm_t_splitk,
        .use_nax = false,
        .split_k = split_k,
        .takes_m = true,
        .grid = .{ n_tiles, m_tiles, split_k },
        .group_dims = .{ 32, 2, 2 },
        .kernel_name = KernelName.print("{s}_qmm_t_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_0_bm_32_bn_32", .{
            @tagName(c.mode), c.dtype.typeString(), c.mode.groupSize(), c.mode.bits(), @intFromBool(c.has_global_scale), @intFromBool(aligned_n),
        }),
    };
}

fn planDispatchQmv(c: QqmmCall) QqmmPlan {
    const mode = @tagName(c.mode);
    const t = c.dtype.typeString();
    const gs = c.mode.groupSize();
    const b = c.mode.bits();
    const hgs = @intFromBool(c.has_global_scale);
    // quantized.cpp:2428-2432: qmv_quad for K in {64, 128}, power-of-2 bits, no global_scale.
    if ((c.k == 128 or c.k == 64) and !c.has_global_scale) {
        return .{
            .call = c,
            .path = .qmv_quad,
            .use_nax = false,
            .has_third_slot = false,
            .grid = .{ c.m, ceilDiv(c.n, 64), 1 },
            .group_dims = .{ 32, 1, 1 },
            .kernel_name = KernelName.print("{s}_qmv_quad_{s}_gs_{d}_b_{d}_d_{d}_batch_0", .{ mode, t, gs, b, c.k }),
        };
    }
    // quantized.cpp:2436-2454: qmv_wide for M >= 2 on all gens for fp modes (tile_cap=5, kl=16).
    if (c.m >= 2) {
        const n_tiles = ceilDiv(c.m, 5);
        const vecs_per_tg = ceilDiv(c.m, n_tiles);
        const rows_per_tg: u32 = (32 / 16) * 2;
        return .{
            .call = c,
            .path = .qmv_wide,
            .use_nax = false,
            .takes_m = true,
            .grid = .{ ceilDiv(c.m, vecs_per_tg), ceilDiv(c.n, rows_per_tg), 1 },
            .group_dims = .{ 32, 2, 1 },
            .kernel_name = KernelName.print("{s}_qmv_wide_{s}_gs_{d}_b_{d}_hgs_{d}_nv_{d}_kl_16_batch_0", .{
                mode, t, gs, b, hgs, vecs_per_tg,
            }),
        };
    }
    // quantized.cpp:465-542: qmv_fast / qmv.
    const fast = (c.k % qmvFastKAlignment(b)) == 0;
    const partial_rows = fast and (c.n % 8 != 0);
    const use_narrow = fast and c.n >= 4096 and c.arch_gen == 17 and c.arch_size == 's' and c.mode == .nvfp4;
    const r: u32 = if (use_narrow) 2 else 4;
    const bn: u32 = 2 * r;
    return .{
        .call = c,
        .path = .qmv,
        .use_nax = false,
        .grid = .{ c.m, ceilDiv(c.n, bn), 1 },
        .group_dims = .{ 32, 2, 1 },
        .kernel_name = KernelName.print("{s}_{s}_{s}_gs_{d}_b_{d}_hgs_{d}_batch_0_pr_{d}_r_{d}", .{
            mode, if (fast) "qmv_fast" else "qmv", t, gs, b, hgs, @intFromBool(partial_rows), r,
        }),
    };
}

/// Verbatim Stock MLX 0.33.0 `QQMatmul::eval_gpu` (`quantized.cpp:2885-2937`).
pub fn planQqmm(c: QqmmCall) QqmmPlan {
    const vector_limit = getQmvBatchLimit(c.k, c.n, c.arch_gen, c.arch_size);
    if (!c.has_global_scale) {
        if (c.m <= 16 and useQmvMmaFp(c)) return planQmvMma(c);
        if (c.m >= 8 and c.m < vector_limit and @as(u64, c.m) * c.n >= 16384 and useQmmNaxSplitK(c)) {
            return planQmmSplitKNax(c);
        }
        if (c.m >= vector_limit) return planQmmSplitK(c);
        return planDispatchQmv(c);
    }
    if (c.w_quantized and c.dtype == .bfloat16 and c.k % 32 == 0 and c.m >= vector_limit) {
        return planQmm(c);
    }
    return planDispatchQmv(c);
}

const QqmmArg = enum { w, scales, global_scale, x, out };
const QqmmDims = struct { plan: *const QqmmPlan };

fn qqmmArg(role: op_contract.OperandRole, required: bool, dtypes: op_contract.DTypeSet) op_contract.ArgContract(QqmmPath) {
    return .{
        .role = role,
        .required = required,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = .exact,
        .in_place_with = null,
    };
}

fn qqmmDimsCheck(facts: *const op_contract.Facts(QqmmArg), d: QqmmDims) op_contract.Error!op_contract.Need(QqmmArg, QqmmDims) {
    const mul = op_contract.checkedMulU64;
    const c = &d.plan.call;
    const gs = c.mode.groupSize();
    const b = c.mode.bits();
    if (c.m == 0 or c.n == 0 or c.k == 0 or c.k % gs != 0) return error.InvalidShape;
    const dt = c.dtype.toDType();
    const out_dt: ext.DType = if (d.plan.split_k > 1) .float32 else dt;
    if (facts.get(.x).?.dtype != dt or facts.get(.out).?.dtype != out_dt) return error.InvalidDType;
    if ((facts.get(.global_scale) != null) != c.has_global_scale) return error.InvalidShape;
    if (c.has_global_scale and c.mode != .nvfp4) return error.InvalidShape;
    const mn = try mul(c.m, c.n);
    const out_elems = if (d.plan.split_k > 1) try mul(mn, d.plan.split_k) else mn;
    return .{
        .dims = d,
        .elems = .init(.{
            .w = try mul(c.n, c.k * b / 32),
            .scales = try mul(c.n, c.k / gs),
            .global_scale = 1,
            .x = try mul(c.m, c.k),
            .out = out_elems,
        }),
    };
}

pub const qqmm_contract: op_contract.OpContract(QqmmArg, QqmmPath, QqmmDims, QqmmDims) = .{
    .args = .init(.{
        .w = qqmmArg(.buffer_ro, true, .only(.uint32)),
        .scales = qqmmArg(.buffer_ro, true, .only(.uint8)),
        .global_scale = qqmmArg(.buffer_ro, false, .only(.float32)),
        .x = qqmmArg(.buffer_ro, true, FLOATS),
        .out = qqmmArg(.buffer_wo, true, FLOATS),
    }),
    .kernels = .init(.{
        .qmv_quad = fpQuadKernelNames(),
        .qmv_wide = fpKernelNames(&.{
            .{ "_qmv_wide_", "_nv_2_kl_16_batch_0" },
            .{ "_qmv_wide_", "_nv_3_kl_16_batch_0" },
            .{ "_qmv_wide_", "_nv_4_kl_16_batch_0" },
            .{ "_qmv_wide_", "_nv_5_kl_16_batch_0" },
        }),
        .qmv = &(fpKernelNames(&.{
            .{ "_qmv_", "_batch_0_pr_0_r_4" },
            .{ "_qmv_fast_", "_batch_0_pr_0_r_4" },
            .{ "_qmv_fast_", "_batch_0_pr_1_r_4" },
        }).* ++ fpQmvFastNarrowKernelNames().*),
        .qmv_mma = fpKernelNames(&.{
            .{ "_qmv_mma_", "_wk_4_bn_16_tm_1" },
            .{ "_qmv_mma_", "_wk_4_bn_16_tm_2" },
            .{ "_qmv_mma_", "_wk_8_bn_16_tm_1" },
            .{ "_qmv_mma_", "_wk_8_bn_16_tm_2" },
        }),
        .qmv_nax = fpKernelNames(&.{.{ "_qmv_nax_", "_wk_8_bn_32" }}),
        .qmm_t = &(fpKernelNames(&.{
            .{ "_qmm_t_", "_alN_0_batch_0_bm_32_bn_32" },
            .{ "_qmm_t_", "_alN_1_batch_0_bm_32_bn_32" },
        }).* ++ fpQmm64KernelNames().*),
        .qmm_t_nax = &(fpKernelNames(&.{
            .{ "_qmm_t_nax_", "_alN_0_batch_0_bm_32_bn_64_wm_2_wn_2" },
            .{ "_qmm_t_nax_", "_alN_1_batch_0_bm_32_bn_64_wm_2_wn_2" },
            .{ "_qmm_t_nax_", "_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2" },
            .{ "_qmm_t_nax_", "_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2" },
        }).* ++ fpQmmNaxStagedKernelNames("qmm_t_nax").*),
        .qmm_t_splitk = fpKernelNames(&.{
            .{ "_qmm_t_splitk_", "_alN_0_batch_0_bm_32_bn_32" },
            .{ "_qmm_t_splitk_", "_alN_1_batch_0_bm_32_bn_32" },
        }),
        .qmm_t_nax_splitk = &(fpKernelNames(&.{
            .{ "_qmm_t_nax_splitk_", "_alN_1_batch_0_bm_32_bn_64_wm_2_wn_2" },
            .{ "_qmm_t_nax_splitk_", "_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2" },
        }).* ++ fpQmmNaxStagedKernelNames("qmm_t_nax_splitk").*),
    }),
    .dims = qqmmDimsCheck,
};

const SplitKAccumArg = enum { partials, y };
const SplitKAccumRoute = enum { accum };
const SplitKAccumDims = struct { m: u32, n: u32, split_k: u32, dtype: FloatDType };

pub const splitk_accum_contract: op_contract.OpContract(SplitKAccumArg, SplitKAccumRoute, SplitKAccumDims, SplitKAccumDims) = .{
    .args = .init(.{
        .partials = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = .only(.float32),
            .dtype_as = null,
            .layout = .initFill(.row_contiguous),
            .extent = .exact,
            .in_place_with = null,
        },
        .y = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = FLOATS,
            .dtype_as = null,
            .layout = .initFill(.row_contiguous),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .accum = &.{
            "steel_gemm_splitk_accum_float16_float32",
            "steel_gemm_splitk_accum_bfloat16_float32",
            "steel_gemm_splitk_accum_float32_float32",
        },
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(SplitKAccumArg), d: SplitKAccumDims) op_contract.Error!op_contract.Need(SplitKAccumArg, SplitKAccumDims) {
            if (d.m == 0 or d.n == 0 or d.split_k < 2) return error.InvalidShape;
            if (facts.get(.y).?.dtype != d.dtype.toDType()) return error.InvalidDType;
            const mn = try op_contract.checkedMulU64(d.m, d.n);
            return .{ .dims = d, .elems = .init(.{ .partials = try op_contract.checkedMulU64(mn, d.split_k), .y = mn }) };
        }
    }.check,
};

pub const QqmmOperands = struct {
    x: ext.Tensor,
    w: ext.Tensor,
    scales: ext.Tensor,
    global_scale: ?ext.Tensor,
    partials: ?ext.Tensor,
    out: ext.Tensor,
};

pub fn encodeQqmm(ctx: *root.Context, enc: *ext.Encoder, p: *const QqmmPlan, o: QqmmOperands) ext.Error!void {
    const c = &p.call;
    const is_splitk = p.split_k > 1;
    const dst = if (is_splitk) (o.partials orelse return ext.Error.InvalidShape) else o.out;
    const facts: op_contract.Facts(QqmmArg) = .init(.{
        .w = o.w.facts(),
        .scales = o.scales.facts(),
        .global_scale = if (o.global_scale) |g| g.facts() else null,
        .x = o.x.facts(),
        .out = dst.facts(),
    });
    const v = try op_contract.validate(&qqmm_contract, p.path, &facts, .{ .plan = p });
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(p.unit()).source,
        p.kernel_name.sliceZ(),
        .mlx_stock,
        &.none,
    );

    const accum_v = if (is_splitk) blk: {
        const af: op_contract.Facts(SplitKAccumArg) = .init(.{ .partials = dst.facts(), .y = o.out.facts() });
        break :blk try op_contract.validate(&splitk_accum_contract, .accum, &af, .{
            .m = c.m,
            .n = c.n,
            .split_k = p.split_k,
            .dtype = c.dtype,
        });
    } else null;
    const accum_pso = if (is_splitk) blk: {
        const ak: [:0]const u8 = switch (c.dtype) {
            .float16 => "steel_gemm_splitk_accum_float16_float32",
            .bfloat16 => "steel_gemm_splitk_accum_bfloat16_float32",
            .float32 => "steel_gemm_splitk_accum_float32_float32",
        };
        break :blk try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
            ctx.dev,
            .msl,
            metal_units.get(.kg_ops_mlx_all_steel_gemm_splitk).source,
            ak,
            .mlx_stock,
            &.none,
        );
    } else null;

    const k_i32: i32 = std.math.cast(i32, c.k) orelse return ext.Error.InvalidShape;
    const n_i32: i32 = std.math.cast(i32, c.n) orelse return ext.Error.InvalidShape;
    const m_i32: i32 = std.math.cast(i32, c.m) orelse return ext.Error.InvalidShape;

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(o.w, 0);
    try enc.setTensorReadOnly(o.scales, 1);
    if (!p.has_third_slot) {
        try enc.setTensorReadOnly(o.x, 2);
        try enc.setTensor(dst, 3);
        try enc.setValue(i32, &k_i32, 4);
        try enc.setValue(i32, &n_i32, 5);
        return enc.launchThreadgroups(v.ticket(), p.grid, p.group_dims);
    }
    if (o.global_scale) |g| try enc.setTensorReadOnly(g, 2);
    try enc.setTensorReadOnly(o.x, 3);
    try enc.setTensor(dst, 4);
    try enc.setValue(i32, &k_i32, 5);
    try enc.setValue(i32, &n_i32, 6);
    if (p.takes_m) try enc.setValue(i32, &m_i32, 7);
    if (!is_splitk) return enc.launchThreadgroups(v.ticket(), p.grid, p.group_dims);

    const split_k_i32: i32 = @intCast(p.split_k);
    const k_partition: i32 = @divExact(k_i32, split_k_i32);
    const partition_stride: i32 = std.math.mul(i32, m_i32, n_i32) catch return ext.Error.InvalidShape;
    try enc.setValue(i32, &k_partition, 8);
    try enc.setValue(i32, &partition_stride, 9);
    try enc.launchThreadgroups(v.ticket(), p.grid, p.group_dims);

    enc.memoryBarrierBuffers();
    const av = accum_v.?;
    const apso = accum_pso.?;
    try enc.bindPipeline(av.ticket(), apso);
    try enc.setTensorReadOnly(dst, 0);
    try enc.setTensor(o.out, 1);
    try enc.setValue(i32, &split_k_i32, 2);
    try enc.setValue(i32, &partition_stride, 3);
    try enc.setValue(i32, &n_i32, 4);
    try enc.launchThreads(av.ticket(), .{ c.n, c.m, 1 }, getBlockDims2d(c.n, c.m, apso.max_tg_threads));
}

// ── `GatherQQMM::eval_gpu` (`quantized.cpp:2940-3064`) ───────────────────────

pub const GatherQqmmCall = struct {
    mode: Mode,
    dtype: FloatDType,
    w_quantized: bool,
    has_global_scale: bool,
    w_ndim: u32,
    m: u32,
    n: u32,
    k: u32,
    b: u32,
    e: u32,
    right_sorted: bool,
    supports_nax: bool,
    enable_tf32: bool,
    arch_gen: u32,
    arch_size: u8,
};

pub const GatherPath = enum { rhs, qmm, qmv };

pub const GatherQqmmPlan = struct {
    call: GatherQqmmCall,
    path: GatherPath,
    use_nax: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    align_n: bool = false,
    align_k: bool = false,
    pub fn unit(self: *const GatherQqmmPlan) metal_units.UnitId {
        return if (self.use_nax) .kg_ops_mlx_all_fp_quantized_nax else .kg_ops_mlx_all_fp_quantized;
    }
};

/// Verbatim Stock MLX 0.33.0 `GatherQQMM::eval_gpu` (`quantized.cpp:2995-3063`).
pub fn planGatherQqmm(c: GatherQqmmCall) GatherQqmmPlan {
    const mode = @tagName(c.mode);
    const t = c.dtype.typeString();
    const gs = c.mode.groupSize();
    const b = c.mode.bits();
    const hgs = @intFromBool(c.has_global_scale);
    const k_req: u32 = if (c.supports_nax) 64 else 32;
    const use_matrix_kernels = c.has_global_scale and c.w_quantized and c.dtype == .bfloat16 and c.w_ndim == 3 and (c.k % k_req == 0);
    const may_nax = c.supports_nax and (c.enable_tf32 or c.dtype != .float32);

    if (use_matrix_kernels and c.m == 1 and c.b >= 16 and c.right_sorted and c.b / c.e >= 4) {
        const bm: u32 = if (!may_nax) 16 else if (c.b / c.e < 64) 32 else 64;
        const bn: u32 = if (may_nax) 64 else 32;
        const bk = bn;
        const base = KernelName.print("{s}_gather_qmm_rhs{s}_{s}_gs_{d}_b_{d}_hgs_{d}_t_1", .{
            mode, if (may_nax) "_nax" else "", t, gs, b, hgs,
        });
        return .{
            .call = c,
            .path = .rhs,
            .use_nax = may_nax,
            .grid = .{ ceilDiv(c.n, bn), @min(c.b, ceilDiv(c.b, bm) + c.e - 1), 1 },
            .group_dims = .{ 32, 2, if (may_nax) 2 else 1 },
            .kernel_name = if (may_nax) KernelName.print("{s}_bm_{d}_bn_{d}", .{ base.slice(), bm, bn }) else base,
            .align_n = c.n % bn == 0,
            .align_k = c.k % bk == 0,
        };
    }

    const vector_limit = getQmvBatchLimit(c.k, c.n, c.arch_gen, c.arch_size);
    if (use_matrix_kernels and c.m >= vector_limit) {
        const use_nax = may_nax and c.k % 64 == 0;
        const tile: u32 = if (use_nax) 64 else 32;
        const base = KernelName.print("{s}_gather_qmm_t{s}_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_0_bm_{d}_bn_{d}", .{
            mode, if (use_nax) "_nax" else "", t, gs, b, hgs, @intFromBool(c.n % tile == 0), tile, tile,
        });
        return .{
            .call = c,
            .path = .qmm,
            .use_nax = use_nax,
            .grid = .{ ceilDiv(c.n, tile), ceilDiv(c.m, tile), c.b },
            .group_dims = .{ 32, 2, 2 },
            .kernel_name = if (use_nax) KernelName.print("{s}_wm_2_wn_2", .{base.slice()}) else base,
        };
    }

    const fast = (c.n % 8 == 0) and (c.k % qmvFastKAlignment(b) == 0);
    return .{
        .call = c,
        .path = .qmv,
        .use_nax = false,
        .grid = .{ c.m, ceilDiv(c.n, 8), c.b },
        .group_dims = .{ 32, 2, 1 },
        .kernel_name = KernelName.print("{s}_gather_{s}_{s}_gs_{d}_b_{d}_hgs_{d}", .{
            mode, if (fast) "qmv_fast" else "qmv", t, gs, b, hgs,
        }),
    };
}

const GatherArg = enum { w, scales, global_scale, x, lhs, rhs, out };
const GatherDims = struct { plan: *const GatherQqmmPlan, x_batch: u64 };

fn gatherArg(role: op_contract.OperandRole, required: bool, dtypes: op_contract.DTypeSet, layout: op_contract.Layout) op_contract.ArgContract(GatherPath) {
    return .{
        .role = role,
        .required = required,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(layout),
        .extent = .exact,
        .in_place_with = null,
    };
}

pub const gather_contract: op_contract.OpContract(GatherArg, GatherPath, GatherDims, GatherDims) = .{
    .args = .init(.{
        .w = gatherArg(.buffer_ro, true, .only(.uint32), .strided),
        .scales = gatherArg(.buffer_ro, true, .only(.uint8), .strided),
        .global_scale = gatherArg(.buffer_ro, false, .only(.float32), .strided),
        .x = gatherArg(.buffer_ro, true, FLOATS, .strided),
        .lhs = gatherArg(.buffer_ro, true, .fromSlice(&.{ .uint32, .int32 }), .strided),
        .rhs = gatherArg(.buffer_ro, false, .only(.uint32), .strided),
        .out = gatherArg(.buffer_wo, true, FLOATS, .row_contiguous),
    }),
    .kernels = .init(.{
        .rhs = fpKernelNames(&.{
            .{ "_gather_qmm_rhs_", "_t_1" },
            .{ "_gather_qmm_rhs_nax_", "_t_1_bm_32_bn_64" },
            .{ "_gather_qmm_rhs_nax_", "_t_1_bm_64_bn_64" },
        }),
        .qmm = fpKernelNames(&.{
            .{ "_gather_qmm_t_", "_alN_0_batch_0_bm_32_bn_32" },
            .{ "_gather_qmm_t_", "_alN_1_batch_0_bm_32_bn_32" },
            .{ "_gather_qmm_t_nax_", "_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2" },
            .{ "_gather_qmm_t_nax_", "_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2" },
        }),
        .qmv = fpKernelNames(&.{ .{ "_gather_qmv_", "" }, .{ "_gather_qmv_fast_", "" } }),
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(GatherArg), d: GatherDims) op_contract.Error!op_contract.Need(GatherArg, GatherDims) {
            const mul = op_contract.checkedMulU64;
            const c = &d.plan.call;
            const gs = c.mode.groupSize();
            const b = c.mode.bits();
            if (c.m == 0 or c.n == 0 or c.k == 0 or c.b == 0 or c.e == 0 or c.k % gs != 0) return error.InvalidShape;
            const dt = c.dtype.toDType();
            if (facts.get(.x).?.dtype != dt or facts.get(.out).?.dtype != dt) return error.InvalidDType;
            if ((facts.get(.global_scale) != null) != c.has_global_scale) return error.InvalidShape;
            if (c.has_global_scale and c.mode != .nvfp4) return error.InvalidShape;
            const is_rhs = d.plan.path == .rhs;
            if (facts.get(.lhs).?.dtype != @as(ext.DType, if (is_rhs) .int32 else .uint32)) return error.InvalidDType;
            if ((facts.get(.rhs) == null) != is_rhs) return error.InvalidShape;
            const rows = try mul(c.e, c.n);
            return .{
                .dims = d,
                .elems = .init(.{
                    .w = try mul(rows, c.k * b / 32),
                    .scales = try mul(rows, c.k / gs),
                    .global_scale = c.e,
                    .x = try mul(try mul(d.x_batch, c.m), c.k),
                    .lhs = if (is_rhs) c.e else c.b,
                    .rhs = c.b,
                    .out = try mul(try mul(c.b, c.m), c.n),
                }),
            };
        }
    }.check,
};

const OffsetsArg = enum { indices, offsets };
const OffsetsRoute = enum { offsets };
const OffsetsDims = struct { m: u32, e: u32 };

pub const offsets_contract: op_contract.OpContract(OffsetsArg, OffsetsRoute, OffsetsDims, OffsetsDims) = .{
    .args = .init(.{
        .indices = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = .only(.uint32),
            .dtype_as = null,
            .layout = .initFill(.row_contiguous),
            .extent = .exact,
            .in_place_with = null,
        },
        .offsets = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = .only(.int32),
            .dtype_as = null,
            .layout = .initFill(.row_contiguous),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{ .offsets = &.{"gather_mm_offsets"} }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(OffsetsArg), d: OffsetsDims) op_contract.Error!op_contract.Need(OffsetsArg, OffsetsDims) {
            if (d.m == 0 or d.e == 0) return error.InvalidShape;
            return .{ .dims = d, .elems = .init(.{ .indices = d.m, .offsets = d.e }) };
        }
    }.check,
};

pub const GatherQqmmOperands = struct {
    x: ext.Tensor,
    w: ext.Tensor,
    scales: ext.Tensor,
    /// Broadcast to `float32[E]` (one per expert) when `has_global_scale`.
    global_scale: ?ext.Tensor,
    lhs_indices: ext.Tensor,
    rhs_indices: ext.Tensor,
    /// `rhs` path only: scratch for `E` int32 group offsets.
    offsets: ?ext.Tensor,
    out: ext.Tensor,
};

pub fn encodeGatherQqmm(ctx: *root.Context, enc: *ext.Encoder, p: *const GatherQqmmPlan, o: GatherQqmmOperands) ext.Error!void {
    const c = &p.call;
    const is_rhs = p.path == .rhs;
    if (is_rhs != (o.offsets != null)) return ext.Error.InvalidShape;
    if (o.x.ndim < 2 or o.w.ndim < 2 or o.scales.ndim < 2) return ext.Error.InvalidShape;

    const facts: op_contract.Facts(GatherArg) = .init(.{
        .w = o.w.facts(),
        .scales = o.scales.facts(),
        .global_scale = if (o.global_scale) |g| g.facts() else null,
        .x = o.x.facts(),
        .lhs = (o.offsets orelse o.lhs_indices).facts(),
        .rhs = if (is_rhs) null else o.rhs_indices.facts(),
        .out = o.out.facts(),
    });
    var x_batch: u64 = 1;
    for (o.x.shape[0 .. o.x.ndim - 2]) |d| x_batch *= std.math.cast(u32, d) orelse return ext.Error.InvalidShape;
    if (is_rhs and x_batch != c.b) return ext.Error.InvalidShape;
    const v = try op_contract.validate(&gather_contract, p.path, &facts, .{ .plan = p, .x_batch = x_batch });

    var fc: root.FnConstants = .{};
    if (is_rhs) {
        fc.putBool(201, p.align_n) catch return ext.Error.InvalidShape;
        fc.putBool(202, p.align_k) catch return ext.Error.InvalidShape;
    }
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(p.unit()).source,
        p.kernel_name.sliceZ(),
        .mlx_stock,
        &fc,
    );
    const k_i32: i32 = std.math.cast(i32, c.k) orelse return ext.Error.InvalidShape;
    const n_i32: i32 = std.math.cast(i32, c.n) orelse return ext.Error.InvalidShape;

    if (o.offsets) |offsets| {
        const off_facts: op_contract.Facts(OffsetsArg) = .init(.{
            .indices = o.rhs_indices.facts(),
            .offsets = offsets.facts(),
        });
        const off_v = try op_contract.validate(&offsets_contract, .offsets, &off_facts, .{ .m = c.b, .e = c.e });
        const off_pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
            ctx.dev,
            .msl,
            metal_units.get(.kg_ops_mlx_gather_mm_offsets).source,
            "gather_mm_offsets",
            .mlx_stock,
            &.none,
        );
        const rows_i32: i32 = std.math.cast(i32, c.b) orelse return ext.Error.InvalidShape;
        const e_i32: i32 = std.math.cast(i32, c.e) orelse return ext.Error.InvalidShape;
        try enc.bindPipeline(off_v.ticket(), off_pso);
        try enc.setTensorReadOnly(o.rhs_indices, 0);
        try enc.setTensor(offsets, 1);
        try enc.setValue(i32, &rows_i32, 2);
        try enc.launchThreads(off_v.ticket(), .{ c.e, 1, 1 }, .{ @min(c.e, off_pso.max_tg_threads), 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindSpecializedPipeline(v.ticket(), pso, &fc);
        try enc.setTensorReadOnly(o.x, 0);
        try enc.setTensorReadOnly(o.w, 1);
        try enc.setTensorReadOnly(o.scales, 2);
        if (o.global_scale) |g| try enc.setTensorReadOnly(g, 3);
        try enc.setTensorReadOnly(offsets, 4);
        try enc.setTensor(o.out, 5);
        try enc.setValue(i32, &rows_i32, 6);
        try enc.setValue(i32, &n_i32, 7);
        try enc.setValue(i32, &k_i32, 8);
        try enc.setValue(i32, &e_i32, 9);
        return enc.launchThreadgroups(v.ticket(), p.grid, p.group_dims);
    }

    try enc.bindSpecializedPipeline(v.ticket(), pso, &fc);
    try enc.setTensorReadOnly(o.w, 0);
    try enc.setTensorReadOnly(o.scales, 1);
    if (o.global_scale) |g| try enc.setTensorReadOnly(g, 2);
    try enc.setTensorReadOnly(o.x, 3);
    try enc.setTensorReadOnly(o.lhs_indices, 4);
    try enc.setTensorReadOnly(o.rhs_indices, 5);
    try enc.setTensor(o.out, 6);
    try enc.setValue(i32, &k_i32, 7);
    try enc.setValue(i32, &n_i32, 8);
    var slot: u32 = 9;
    if (p.path == .qmm) {
        const m_i32: i32 = std.math.cast(i32, c.m) orelse return ext.Error.InvalidShape;
        try enc.setValue(i32, &m_i32, slot);
        slot += 1;
    }

    // `add_strides_and_shapes` (quantized.cpp:155-183; no biases for FP modes).
    slot = try setShape(enc, o.x, slot);
    slot = try setShape(enc, o.w, slot);
    slot = try setSlice(enc, i64, o.scales.strides[0..o.scales.ndim], slot);

    // `add_gather_strides_and_shapes` (quantized.cpp:185-200).
    const nd: usize = o.lhs_indices.ndim;
    if (o.rhs_indices.ndim != nd or !std.mem.eql(i32, o.lhs_indices.shape[0..nd], o.rhs_indices.shape[0..nd])) return ext.Error.InvalidShape;
    var strides: [2]stock_kernel.Strides = @splat(@splat(0));
    @memcpy(strides[0][0..nd], o.lhs_indices.strides[0..nd]);
    @memcpy(strides[1][0..nd], o.rhs_indices.strides[0..nd]);
    const col = stock_kernel.collapse_contiguous_dims(2, o.lhs_indices.shape[0..nd], strides);
    const col_nd: usize = @max(col.ndim, 1);
    const col_nd_i32: i32 = @intCast(col_nd);
    try enc.setValue(i32, &col_nd_i32, slot);
    slot = try setSlice(enc, i32, col.shape[0..col_nd], slot + 1);
    slot = try setSlice(enc, i64, col.strides[0][0..col_nd], slot);
    _ = try setSlice(enc, i64, col.strides[1][0..col_nd], slot);
    return enc.launchThreadgroups(v.ticket(), p.grid, p.group_dims);
}

fn setShape(enc: *ext.Encoder, t: ext.Tensor, slot: u32) ext.Error!u32 {
    const batch_nd: i32 = @intCast(t.ndim - 2);
    try enc.setValue(i32, &batch_nd, slot);
    const next = try setSlice(enc, i32, t.shape[0..t.ndim], slot + 1);
    return setSlice(enc, i64, t.strides[0..t.ndim], next);
}

fn setSlice(enc: *ext.Encoder, comptime T: type, s: []const T, slot: u32) ext.Error!u32 {
    const bytes = std.mem.sliceAsBytes(s);
    try enc.setBytes(bytes.ptr, bytes.len, slot);
    return slot + 1;
}
