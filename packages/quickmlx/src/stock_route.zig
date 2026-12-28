// SPDX-License-Identifier: Apache-2.0
//! Single route owner for stock MLX 0.33.0 matmul-family kernel selection (`#579` route-class).
//!
//! `gather_qmm` has its own owner, `stock_gather_qmm.zig`.
//!
//! Affine `quantized_matmul` (`#579`, `#1360`): split strictly into two layers:
//! 1. `chooseQmm`: one-to-one transliteration of stock MLX v0.33.0's `QuantizedMatmul::eval_gpu`,
//!    `dispatch_qmm_t`, `dispatch_qmv`, `dispatch_qmm_n`, `qmm_splitk`, `qmm_splitk_nax`, `qmm_nax`,
//!    `qmv_mma`, and `qvm_splitk` (`mlx/backend/metal/quantized.cpp`). Knows nothing about which
//!    Metal units are instantiated.
//! 2. `mapQmmChoice`: maps `MlxQmmChoice` onto an instantiated vendored kernel plan (`.stock`) or
//!    declines (`.unavailable`) without altering MLX's choice. `routeQmm` composes both.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const stock_kernel = @import("stock_kernel.zig");

pub const QuantMode = enum {
    affine,
    mxfp8,
    mxfp4,
    nvfp4,
    pub fn prefix(self: QuantMode) []const u8 {
        return switch (self) {
            .affine => "affine",
            .mxfp8 => "mxfp8",
            .mxfp4 => "mxfp4",
            .nvfp4 => "nvfp4",
        };
    }

    pub fn isFp(self: QuantMode) bool {
        return self != .affine;
    }
};

pub const FloatDType = enum {
    float16,
    bfloat16,
    float32,
    pub fn fromDType(dt: ext.DType) ?FloatDType {
        return switch (dt) {
            .float16 => .float16,
            .bfloat16 => .bfloat16,
            .float32 => .float32,
            else => null,
        };
    }

    /// `get_type_string` (mlx/backend/metal/utils.h).
    pub fn typeString(self: FloatDType) []const u8 {
        return switch (self) {
            .float16 => "float16_t",
            .bfloat16 => "bfloat16_t",
            .float32 => "float",
        };
    }

    pub fn byteSize(self: FloatDType) u32 {
        return switch (self) {
            .float16, .bfloat16 => 2,
            .float32 => 4,
        };
    }

    pub fn toDType(self: FloatDType) ext.DType {
        return switch (self) {
            .float16 => .float16,
            .bfloat16 => .bfloat16,
            .float32 => .float32,
        };
    }
};

pub const KernelName = struct {
    buf: [160]u8 = undefined,
    len: usize = 0,
    pub fn slice(self: *const KernelName) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn sliceZ(self: *const KernelName) [:0]const u8 {
        return self.buf[0..self.len :0];
    }

    pub fn print(comptime fmt: []const u8, args: anytype) KernelName {
        var k: KernelName = .{};
        const s = std.fmt.bufPrint(k.buf[0 .. k.buf.len - 1], fmt, args) catch unreachable;
        k.len = s.len;
        k.buf[k.len] = 0;
        return k;
    }
};

/// Collapses contiguous dimensions of broadcast `(lhs_indices, rhs_indices)` exactly as Stock MLX
/// 0.33.0's `add_gather_strides_and_shapes` (`mlx/backend/metal/quantized.cpp:186-200`).
/// A 0-D scalar batch normalizes to `ndim = 1, shape = {1}, strides = {0}, {0}` so Metal receives
/// non-empty parameter buffers and `adjust_matrix_offsets` takes its `batch_ndims == 1` fast path.
pub fn collapseGatherIndexDims(
    shape: []const i32,
    lhs_strides: []const i64,
    rhs_strides: []const i64,
) stock_kernel.Collapsed(2) {
    if (shape.len == 0) {
        return .{
            .ndim = 1,
            .shape = @splat(1),
            .strides = @splat(@splat(0)),
        };
    }
    var st: [2]stock_kernel.Strides = @splat(@splat(0));
    @memcpy(st[0][0..shape.len], lhs_strides[0..shape.len]);
    @memcpy(st[1][0..shape.len], rhs_strides[0..shape.len]);
    return stock_kernel.collapse_contiguous_dims(2, shape, st);
}

fn typeName(dtype: FloatDType) []const u8 {
    return switch (dtype) {
        .float16 => "float16",
        .bfloat16 => "bfloat16",
        .float32 => "float32",
    };
}

fn steelUnit(dtype: FloatDType) metal_units.UnitId {
    return switch (dtype) {
        .float16 => .kg_ops_steel_gemm_f16,
        .bfloat16 => .kg_ops_steel_gemm_bf16,
        .float32 => .kg_ops_steel_gemm_f32,
    };
}

fn steelNaxUnit(dtype: FloatDType) metal_units.UnitId {
    return switch (dtype) {
        .float16 => .kg_ops_steel_gemm_f16_nax,
        .bfloat16 => .kg_ops_steel_gemm_bf16_nax,
        .float32 => .kg_ops_steel_gemm_f32_nax,
    };
}

fn steelSplitKNaxUnit(dtype: FloatDType) metal_units.UnitId {
    return switch (dtype) {
        .float16 => .kg_ops_steel_gemm_splitk_f16_nax,
        .bfloat16 => .kg_ops_steel_gemm_splitk_bf16_nax,
        .float32 => .kg_ops_steel_gemm_splitk_f32_nax,
    };
}

fn gemvUnit(dtype: FloatDType) metal_units.UnitId {
    return switch (dtype) {
        .float16 => .kg_ops_gemv_f16,
        .bfloat16 => .kg_ops_gemv_bf16,
        .float32 => .kg_ops_gemv_f32,
    };
}

const MAX_DIMS = op_contract.MAX_DIMS;
const Strides = [MAX_DIMS]i64;

/// Batch shape and element strides after MLX's `collapse_batches` (`common/matmul.h`).
pub const BatchDims = struct {
    ndim: u32,
    shape: [MAX_DIMS]i32,
    a: Strides,
    b: Strides,
    c: Strides,
    /// One matrix: shape {1}, strides {0}.
    pub const one: BatchDims = .{
        .ndim = 1,
        .shape = @splat(1),
        .a = @splat(0),
        .b = @splat(0),
        .c = @splat(0),
    };

    pub fn last(self: *const BatchDims, strides: *const Strides) i64 {
        return strides[self.ndim - 1];
    }

    pub fn count(self: *const BatchDims) ?u32 {
        var n: u64 = 1;
        for (self.shape[0..self.ndim]) |d| {
            if (d <= 0) return null;
            n = std.math.mul(u64, n, @intCast(d)) catch return null;
        }
        return std.math.cast(u32, n);
    }

    /// MLX's `collapse_contiguous_dims` over the batch axes of a, b and (for addmm) c.
    pub fn collapse(shape: []const i32, a: []const i64, b: []const i64, c: ?[]const i64) BatchDims {
        if (shape.len == 0) return one;
        var out = one;
        out.ndim = 0;
        // `open`: the current group already holds an axis that is not 1.
        var open = false;
        var size: i64 = shape[0];
        for (shape, 0..) |dim, i| {
            if (i > 0) {
                size *|= dim;
                const joins = a[i] * dim == a[i - 1] and b[i] * dim == b[i - 1] and
                    (if (c) |cs| cs[i] * dim == cs[i - 1] else true) and size <= std.math.maxInt(i32);
                if (!joins) {
                    size = dim;
                    open = false;
                }
            }
            if (dim == 1) continue;
            const g = if (open) out.ndim - 1 else out.ndim;
            out.shape[g] = if (open) out.shape[g] * dim else dim;
            out.a[g] = a[i];
            out.b[g] = b[i];
            if (c) |cs| out.c[g] = cs[i];
            if (!open) out.ndim += 1;
            open = true;
        }
        return if (out.ndim == 0) one else out;
    }
};

/// Refuses an operand whose kernel reads would leave its view: `rows` by `cols` elements at
/// strides `row_stride` and `col_stride`, repeated over the batch.
fn checkMatmulAccess(
    f: op_contract.ArgFacts,
    batch: *const BatchDims,
    batch_strides: *const Strides,
    rows: i64,
    cols: i64,
    row_stride: i64,
    col_stride: i64,
) op_contract.Error!void {
    const span = try op_contract.computeSpan(f);
    if (span.elems == 0) return error.InvalidShape;
    var lo: i128 = 0;
    var hi: i128 = 0;
    const add = struct {
        fn add(l: *i128, h: *i128, extent: i64, stride: i64) void {
            const d = (@as(i128, extent) - 1) * stride;
            if (d < 0) l.* += d else h.* += d;
        }
    }.add;
    add(&lo, &hi, rows, row_stride);
    add(&lo, &hi, cols, col_stride);
    for (batch.shape[0..batch.ndim], batch_strides[0..batch.ndim]) |d, s| add(&lo, &hi, d, s);
    const elem_bytes: i128 = @intCast(f.dtype.byteSize());
    const base: i128 = @intCast(f.byte_offset);
    if (base + lo * elem_bytes < span.byte_lo or base + (hi + 1) * elem_bytes > span.byte_hi) return error.InvalidShape;
}

/// Exact ABI match to `mlx::steel::GEMMParams` (`steel/gemm/params.h`).
pub const GemmParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .stock_mlx;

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
    pub const qs_kernel_abi: op_contract.ParamsTag = .stock_mlx;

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

/// Exact ABI match to `mlx::steel::GEMMAddMMParams` (`steel/gemm/params.h`).
pub const GemmAddMMParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .stock_mlx;

    ldc: i32,
    fdc: i32,
    batch_stride_c: i64,
    alpha: f32,
    beta: f32,
};

comptime {
    std.debug.assert(@sizeOf(GemmAddMMParams) == 24);
    std.debug.assert(@offsetOf(GemmAddMMParams, "batch_stride_c") == 8);
    std.debug.assert(@offsetOf(GemmAddMMParams, "alpha") == 16);
    std.debug.assert(@offsetOf(GemmAddMMParams, "beta") == 20);
}

/// `beta * c` of an addmm: strides of c's last two axes.
pub const AddMMBias = struct {
    ldc: i32,
    fdc: i32,
    alpha: f32,
    beta: f32,
};

pub const MatmulCall = struct {
    dtype: FloatDType,
    m: i32,
    n: i32,
    k: i32,
    ldb: i32,
    batch_size_out: i32,
    batch_ndim: i32 = 1,
    transpose_a: bool,
    transpose_b: bool,
    supports_nax: bool,
    /// Trailing architecture size letter (`'p'`, `'g'`, `'s'`, `'c'`, `'d'`).
    arch_size: u8,
    /// Stock MLX 0.33.0 `env::enable_tf32()` default (`mlx/utils.h:193`) is `true`.
    enable_tf32: bool = true,
    has_c: bool = false,
    alpha: f32 = 1.0,
    beta: f32 = 0.0,
    /// Allow `m == 1` or `n == 1` when called directly from `steel_matmul` / `steel_matmul_regular`
    /// (e.g., `explicit_gemm_conv_ND_gpu`, where Stock MLX does not redirect to `gemv`).
    allow_unit_mn: bool = false,
    /// Direct `steel_matmul_regular` call (`matmul.h:36` -> `steel_matmul_regular_axpby<false>`),
    /// bypassing split-K, thin-NAX, and NAX regular dispatch (used by `explicit_gemm_conv_group_ND_gpu`).
    force_regular_non_nax: bool = false,
    /// Direct `steel_matmul` callers (e.g. `sdpa_full_self_attention_blocked`) may pass `m == 1`
    /// on trailing query tiles without falling back to GEMV (`scaled_dot_product_attention.cpp:168-221`).
    allow_m1: bool = false,
    /// When true, route Stock MLX `complex64` kernels (`.uint64` carrier, no NAX, complex64 split-K partials).
    is_complex64: bool = false,
};

/// One-pass GEMM: `steel_gemm_fused`, `steel_gemm_fused_nax` and `steel_gemm_thin_nax`.
pub const SteelFusedPlan = struct {
    dtype: FloatDType,
    is_complex64: bool = false,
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
    k_iterations: i32,
    /// Function constant 10; the thin kernel does not have it.
    has_batch: ?bool,
    use_out_source: bool = false,
    do_axpby: bool = false,
    align_m: bool,
    align_n: bool,
    align_k: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    pub fn fnConstants(self: SteelFusedPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        if (self.has_batch) |hb| fc.putBool(10, hb) catch unreachable;
        fc.putBool(100, self.use_out_source) catch unreachable;
        fc.putBool(110, self.do_axpby) catch unreachable;
        fc.putBool(200, self.align_m) catch unreachable;
        fc.putBool(201, self.align_n) catch unreachable;
        fc.putBool(202, self.align_k) catch unreachable;
        return fc;
    }
};

/// Two-pass GEMM: float32 (or complex64 for complex64 inputs) partial products over slices of K, then their sum.
pub const SteelSplitKPlan = struct {
    dtype: FloatDType,
    is_complex64: bool = false,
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
    do_axpby: bool = false,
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

pub const MatmulRoute = union(enum) {
    fused_nax: SteelFusedPlan,
    thin_nax: SteelFusedPlan,
    splitk_nax: SteelSplitKPlan,
    fused: SteelFusedPlan,
    splitk: SteelSplitKPlan,
    /// Not a GEMM (`min(M, N) <= 1` or an empty operand), or too large for MLX's 32-bit sizes.
    invalid,
};

fn ceilDivI32(a: i32, b: i32) i32 {
    return std.math.divCeil(i32, a, b) catch unreachable;
}

/// Exact port of `std::min(std::max(2, next_power_of_2(ratio)), 32)` (`matmul.cpp:569`).
fn splitKPartitionsNonNax(ratio: i32) i32 {
    if (ratio <= 2) return 2;
    if (ratio >= 32) return 32;
    const u: u32 = @intCast(ratio);
    const p2 = std.math.ceilPowerOfTwo(u32, u) catch 32;
    return @intCast(@min(p2, 32));
}

/// `steel_matmul_axpby` (`matmul.cpp:922-1155`) after the batch axes are collapsed.
pub fn routeMatmul(call: MatmulCall) MatmulRoute {
    const min_m: i32 = if (call.allow_unit_mn or call.allow_m1) 1 else 2;
    const min_n: i32 = if (call.allow_unit_mn) 1 else 2;
    if (call.m < min_m or call.n < min_n or call.k <= 0 or call.batch_size_out <= 0 or call.batch_ndim <= 0) return .invalid;

    const use_nax = !call.is_complex64 and !call.force_regular_non_nax and call.supports_nax and (call.enable_tf32 or call.dtype != .float32);
    const devc = call.arch_size;
    const ta_ch: u8 = if (call.transpose_a) 't' else 'n';
    const tb_ch: u8 = if (call.transpose_b) 't' else 'n';
    const tname: []const u8 = if (call.is_complex64) "complex64" else typeName(call.dtype);
    const use_out_source = call.has_c and (call.alpha != 0.0 or call.beta != 1.0);
    const fused_do_axpby = use_out_source and (call.alpha != 1.0 or call.beta != 1.0);
    const splitk_do_axpby = call.has_c and (call.alpha != 1.0 or call.beta != 0.0);

    // Case 1: split-K without NAX (`matmul.cpp:1009`)
    if (!call.force_regular_non_nax and !use_nax and call.batch_size_out == 1) {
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
            const partition_stride = std.math.mul(i32, call.m, call.n) catch return .invalid;
            _ = std.math.mul(i32, split_k_partitions, partition_stride) catch return .invalid;
            const gemm_k_iters = @divTrunc(@divTrunc(call.k, bk), split_k_partitions);

            const mn_aligned = (@rem(call.m, bm) == 0) and (@rem(call.n, bn) == 0);
            const k_aligned = (@rem(call.k, bk) == 0);
            const tn = ceilDivI32(call.n, bn);
            const tm = ceilDivI32(call.m, bm);
            const accum_tname: []const u8 = if (call.is_complex64) "complex64" else "float32";
            const splitk_unit: metal_units.UnitId = if (call.is_complex64) .kg_ops_mlx_all_steel_gemm_splitk else steelUnit(call.dtype);

            return .{ .splitk = .{
                .dtype = call.dtype,
                .is_complex64 = call.is_complex64,
                .unit = splitk_unit,
                .accum_unit = splitk_unit,
                .math_mode = if (call.is_complex64) .mlx_stock else .mlx_safe,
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
                .split_k_partition_size = gemm_k_iters * bk,
                .gemm_k_iterations_aligned = gemm_k_iters,
                .do_axpby = splitk_do_axpby,
                .align_m = mn_aligned,
                .align_n = mn_aligned,
                .use_fn_constants = false,
                .grid = .{ @intCast(tn), @intCast(tm), @intCast(split_k_partitions) },
                .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
                .kernel_name = KernelName.print(
                    "steel_gemm_splitk_{c}{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_MN_{c}aligned_K_{c}aligned",
                    .{ ta_ch, tb_ch, tname, accum_tname, bm, bn, bk, wm, wn, @as(u8, if (mn_aligned) 't' else 'n'), @as(u8, if (k_aligned) 't' else 'n') },
                ),
            } };
        }
    }

    // Case 2: few output rows or columns, 16-bit types only (`matmul.cpp:1031-1094`)
    if (use_nax and call.batch_size_out == 1 and !call.transpose_a and call.dtype != .float32 and
        (call.n <= 64 or (call.m <= 64 and call.transpose_b)) and
        (call.transpose_b or @as(i64, call.k) * @as(i64, call.ldb) <= std.math.maxInt(i32)))
    {
        const sn: i32 = if (call.m < 2048) 1 else 2;
        const ks: i32 = @divExact(4, sn);
        const tm = ceilDivI32(call.m, 32);
        const tn = ceilDivI32(call.n, 32 * sn);
        const groups = std.math.mul(i32, tm, tn) catch return .invalid;
        return .{ .thin_nax = .{
            .dtype = call.dtype,
            .unit = if (call.dtype == .bfloat16) .kg_ops_steel_gemm_thin_bf16_nax else .kg_ops_steel_gemm_thin_f16_nax,
            .math_mode = .mlx_safe,
            .bm = 32,
            .bn = 32 * sn,
            .bk = 64,
            .wm = 1,
            .wn = sn,
            .swizzle_log = 0,
            .tiles_n = tn,
            .tiles_m = tm,
            .k_iterations = ceilDivI32(ceilDivI32(call.k, 64), ks),
            .has_batch = null,
            .use_out_source = use_out_source,
            .do_axpby = fused_do_axpby,
            .align_m = (@rem(call.m, 32) == 0),
            .align_n = (@rem(call.n, 32 * sn) == 0),
            .align_k = (@rem(call.k, 64) == 0),
            .grid = .{ @intCast(groups), 1, 1 },
            .group_dims = .{ @intCast(32 * sn * ks), 1, 1 },
            .kernel_name = KernelName.print("steel_gemm_thin_nax_n{c}_{s}_um2_un2_sm1_sn{d}_ks{d}", .{ tb_ch, tname, sn, ks }),
        } };
    }

    // Case 3: split-K with NAX (`matmul.cpp:1097`, `steel_gemm_splitk_axpby_nax` :705-915)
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
            if (part_size <= 0) return .invalid;

            const split_k_partitions = ceilDivI32(call.k, part_size);
            const partition_stride = std.math.mul(i32, call.m, call.n) catch return .invalid;
            _ = std.math.mul(i32, split_k_partitions, partition_stride) catch return .invalid;

            const tn = ceilDivI32(call.n, bn);
            const tm = ceilDivI32(call.m, bm);
            const swizzle_log: i32 = if (devc == 'd')
                (if (call.m > call.n) @as(i32, 0) else @as(i32, 1))
            else
                (if (tm <= 3) @as(i32, 0) else @as(i32, 1));
            const tile: i32 = @as(i32, 1) << @intCast(swizzle_log);
            const tm_swizzled = ceilDivI32(tm, tile);
            const tn_swizzled = std.math.mul(i32, tn, tile) catch return .invalid;
            const tiles_per_part = std.math.mul(i32, tn_swizzled, tm_swizzled) catch return .invalid;
            const grid_x = std.math.mul(i32, tiles_per_part, split_k_partitions) catch return .invalid;

            return .{ .splitk_nax = .{
                .dtype = call.dtype,
                .unit = steelSplitKNaxUnit(call.dtype),
                .accum_unit = steelUnit(call.dtype),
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
                .gemm_k_iterations_aligned = @divTrunc(part_size, bk),
                .do_axpby = splitk_do_axpby,
                .align_m = (@rem(call.m, bm) == 0),
                .align_n = (@rem(call.n, bn) == 0),
                .use_fn_constants = true,
                .grid = .{ @intCast(grid_x), 1, 1 },
                .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
                .kernel_name = KernelName.print(
                    "steel_gemm_splitk_nax_{c}{c}_{s}_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
                    .{ ta_ch, tb_ch, tname, bm, bn, bk, wm, wn },
                ),
            } };
        }
    }

    var bm: i32 = undefined;
    var bn: i32 = undefined;
    var bk: i32 = undefined;
    var wm: i32 = undefined;
    var wn: i32 = undefined;
    if (use_nax) {
        // `steel_matmul_regular_axpby_nax` (`matmul.cpp:206-232`)
        bm, bn, bk, wm, wn = .{ 128, 128, 512, 4, 4 };
        if (devc == 's' or devc == 'c') {
            bk = if (call.k >= 8192 and @as(i64, call.k) > @as(i64, call.m) + @as(i64, call.n)) 64 else 256;
            bm = 64;
            wm = 2;
        } else if (devc == 'd') {
            if (call.n > call.m) {
                bn = 64;
                wn = 2;
            } else {
                bm = 64;
                wm = 2;
            }
        }
    } else {
        // `steel_matmul_regular_axpby` with `GEMM_TPARAM_MACRO` (`matmul.cpp:91-172, 393-406`)
        const half_type = call.is_complex64 or call.dtype != .float32;
        const nt = !call.transpose_a and call.transpose_b;
        bm, bn, bk, wm, wn = .{ 64, 64, 16, 2, 2 };
        if (devc == 'g' or devc == 'p') {
            if (call.is_complex64) {
                bm, bn, bk, wm, wn = .{ 64, 32, 8, 4, 1 };
            } else if (nt) {
                bm, bn, bk, wm, wn = .{ 64, 32, 32, 2, 2 };
            } else if (half_type) {
                bm, bn, bk, wm, wn = .{ 64, 64, 16, 1, 2 };
            }
        } else if (devc == 'd') {
            const total_mn = @as(u64, @intCast(call.batch_size_out)) * @as(u64, @intCast(call.m)) * @as(u64, @intCast(call.n));
            if (total_mn >= (@as(u64, 1) << 20)) {
                if (half_type) {
                    if (2 * @as(i64, @max(call.m, call.n)) > call.k) {
                        bm, bn, bk, wm, wn = .{ 64, 64, 16, 1, 2 };
                    } else if (nt) {
                        bm, bn, bk, wm, wn = .{ 64, 32, 32, 2, 2 };
                    } else {
                        bm, bn, bk, wm, wn = .{ 32, 64, 16, 1, 2 };
                    }
                }
            } else if (half_type) {
                if (nt) {
                    bm, bn, bk, wm, wn = .{ 64, 32, 32, 2, 2 };
                } else {
                    bm, bn, bk, wm, wn = .{ 64, 64, 16, 1, 2 };
                }
            } else if (nt) {
                bm, bn, bk, wm, wn = .{ 32, 64, 16, 1, 2 };
            } else {
                bm, bn, bk, wm, wn = .{ 64, 32, 32, 2, 2 };
            }
        }
        if (call.m <= 32 and @as(i64, call.batch_size_out) * @as(i64, call.k) * @as(i64, call.n) >= (1 << 18)) {
            bm, bn, bk, wm, wn = .{ 32, 32, 16, 2, 2 };
        }
    }

    const tn = ceilDivI32(call.n, bn);
    const tm = ceilDivI32(call.m, bm);
    const swizzle_log: i32 = if (!use_nax)
        0
    else if (devc == 's' or devc == 'c')
        2
    else if (devc == 'd')
        (if (call.m > call.n) @as(i32, 0) else @as(i32, 2))
    else
        (if (tm <= 3) @as(i32, 0) else @as(i32, 1));
    const tile: i32 = @as(i32, 1) << @intCast(swizzle_log);
    const grid_x = std.math.mul(i32, tn, tile) catch return .invalid;
    const grid_y = ceilDivI32(tm, tile);

    const plan: SteelFusedPlan = .{
        .dtype = call.dtype,
        .is_complex64 = call.is_complex64,
        .unit = if (call.is_complex64) .kg_ops_mlx_all_steel_gemm_fused else if (use_nax) steelNaxUnit(call.dtype) else steelUnit(call.dtype),
        .math_mode = if (call.is_complex64) .mlx_stock else .mlx_safe,
        .bm = bm,
        .bn = bn,
        .bk = bk,
        .wm = wm,
        .wn = wn,
        .swizzle_log = swizzle_log,
        .tiles_n = tn,
        .tiles_m = tm,
        .k_iterations = @divTrunc(call.k, bk),
        .has_batch = call.batch_ndim > 1,
        .use_out_source = use_out_source,
        .do_axpby = fused_do_axpby,
        .align_m = (@rem(call.m, bm) == 0),
        .align_n = (@rem(call.n, bn) == 0),
        .align_k = (@rem(call.k, bk) == 0),
        .grid = .{ @intCast(grid_x), @intCast(grid_y), @intCast(call.batch_size_out) },
        .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
        .kernel_name = KernelName.print(
            "steel_gemm_fused_{s}{c}{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
            .{ if (use_nax) "nax_" else "", ta_ch, tb_ch, tname, tname, bm, bn, bk, wm, wn },
        ),
    };
    return if (use_nax) .{ .fused_nax = plan } else .{ .fused = plan };
}

const TRANSPOSES = [_][]const u8{ "nn", "nt", "tn", "tt" };

fn steelNames(comptime fmt: []const u8, comptime cfgs: []const [5]i32) [cfgs.len * 4][:0]const u8 {
    @setEvalBranchQuota(400_000);
    var out: [cfgs.len * 4][:0]const u8 = undefined;
    for (cfgs, 0..) |c, i| {
        for (TRANSPOSES, 0..) |t, j| out[i * 4 + j] = std.fmt.comptimePrint(fmt, .{ t, c[0], c[1], c[2], c[3], c[4] });
    }
    return out;
}

const MatmulArg = enum { a, b, c, y_out };
const SteelFusedRoute = enum { fused, fused_nax };
const SteelThinRoute = enum { thin_nax };
const SteelSplitKRoute = enum { splitk, splitk_nax };
const MatmulDims = struct {
    batch: BatchDims,
    batch_size: u32,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    transpose_a: bool,
    transpose_b: bool,
    split_k: u32 = 1,
    bias: ?AddMMBias = null,
};

fn matmulDims(facts: *const op_contract.Facts(MatmulArg), d: MatmulDims) op_contract.Error!op_contract.Need(MatmulArg, MatmulDims) {
    if (d.batch_size == 0 or d.m < 1 or d.n < 1 or d.k < 1 or d.split_k == 0) return error.InvalidShape;
    if (d.split_k > 1 and d.batch_size != 1) return error.InvalidShape;
    const af = facts.get(.a).?;
    const bf = facts.get(.b).?;
    const as: [2]i64 = if (d.transpose_a) .{ 1, d.lda } else .{ d.lda, 1 };
    const bs: [2]i64 = if (d.transpose_b) .{ 1, d.ldb } else .{ d.ldb, 1 };
    try checkMatmulAccess(af, &d.batch, &d.batch.a, d.m, d.k, as[0], as[1]);
    try checkMatmulAccess(bf, &d.batch, &d.batch.b, d.k, d.n, bs[0], bs[1]);
    const c_elems: u64 = if (d.bias) |bias| blk: {
        const cf = facts.get(.c) orelse return error.InvalidShape;
        try checkMatmulAccess(cf, &d.batch, &d.batch.c, d.m, d.n, bias.ldc, bias.fdc);
        break :blk try op_contract.checkedElemCount(cf);
    } else 0;
    const mn = try op_contract.checkedMulU64(@intCast(d.m), @intCast(d.n));
    return .{
        .dims = d,
        .elems = .init(.{
            .a = try op_contract.checkedElemCount(af),
            .b = try op_contract.checkedElemCount(bf),
            .c = c_elems,
            .y_out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(d.batch_size, mn), d.split_k),
        }),
    };
}

fn matmulArg(comptime Route: type, role: op_contract.OperandRole, required: bool, dtype: ext.DType) op_contract.ArgContract(Route) {
    return .{
        .role = role,
        .required = required,
        .rank = op_contract.Rank.any,
        .dtypes = .only(dtype),
        .dtype_as = null,
        .layout = .initFill(if (role == .buffer_wo) .row_contiguous else .strided),
        .extent = .exact,
        .in_place_with = null,
    };
}

/// The contracts of one element type: the only kernels each route may launch.
pub fn MatmulContracts(comptime dtype: FloatDType) type {
    return struct {
        const t = typeName(dtype);
        const dt = dtype.toDType();

        const fused_names = switch (dtype) {
            .float32 => steelNames("steel_gemm_fused_{s}_float32_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", &.{
                .{ 64, 64, 16, 2, 2 }, .{ 32, 32, 16, 2, 2 }, .{ 64, 32, 32, 2, 2 },
            }) ++ [1][:0]const u8{"steel_gemm_fused_nt_float32_float32_bm32_bn64_bk16_wm1_wn2"},
            .float16, .bfloat16 => steelNames("steel_gemm_fused_{s}_" ++ t ++ "_" ++ t ++ "_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", &.{
                .{ 64, 64, 16, 2, 2 }, .{ 64, 64, 16, 1, 2 }, .{ 64, 32, 32, 2, 2 }, .{ 32, 64, 16, 1, 2 }, .{ 32, 32, 16, 2, 2 },
            }),
        };
        const fused_nax_names = steelNames("steel_gemm_fused_nax_{s}_" ++ t ++ "_" ++ t ++ "_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", &.{
            .{ 128, 128, 512, 4, 4 }, .{ 64, 128, 256, 2, 4 }, .{ 64, 128, 64, 2, 4 }, .{ 128, 64, 512, 4, 2 }, .{ 64, 128, 512, 2, 4 },
        });
        /// Not for float32: MLX has no thin kernel for it, and nothing refers to this then.
        const thin_names = [_][:0]const u8{
            "steel_gemm_thin_nax_nn_" ++ t ++ "_um2_un2_sm1_sn1_ks4",
            "steel_gemm_thin_nax_nt_" ++ t ++ "_um2_un2_sm1_sn1_ks4",
            "steel_gemm_thin_nax_nn_" ++ t ++ "_um2_un2_sm1_sn2_ks2",
            "steel_gemm_thin_nax_nt_" ++ t ++ "_um2_un2_sm1_sn2_ks2",
        };
        const splitk_names: [64][:0]const u8 = blk: {
            @setEvalBranchQuota(400_000);
            var out: [64][:0]const u8 = undefined;
            var i: usize = 0;
            for ([_][2]i32{ .{ 16, 16 }, .{ 16, 32 }, .{ 32, 16 }, .{ 32, 32 } }) |s| {
                for (TRANSPOSES) |tr| {
                    for ([_]u8{ 't', 'n' }) |mn_f| {
                        for ([_]u8{ 't', 'n' }) |k_f| {
                            out[i] = std.fmt.comptimePrint(
                                "steel_gemm_splitk_{s}_" ++ t ++ "_float32_bm{d}_bn{d}_bk16_wm2_wn2_MN_{c}aligned_K_{c}aligned",
                                .{ tr, s[0], s[1], mn_f, k_f },
                            );
                            i += 1;
                        }
                    }
                }
            }
            break :blk out;
        };
        const splitk_nax_names = steelNames("steel_gemm_splitk_nax_{s}_" ++ t ++ "_float32_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", &.{
            .{ 64, 64, 256, 2, 2 }, .{ 128, 128, 512, 4, 4 }, .{ 128, 64, 512, 4, 2 }, .{ 64, 128, 512, 2, 4 },
        });
        const accum_name: [:0]const u8 = "steel_gemm_splitk_accum_" ++ t ++ "_float32";
        const accum_axpby_name: [:0]const u8 = accum_name ++ "_axbpy";

        pub const steel_fused_contract: op_contract.OpContract(MatmulArg, SteelFusedRoute, MatmulDims, MatmulDims) = .{
            .args = .init(.{
                .a = matmulArg(SteelFusedRoute, .buffer_ro, true, dt),
                .b = matmulArg(SteelFusedRoute, .buffer_ro, true, dt),
                .c = matmulArg(SteelFusedRoute, .buffer_ro, false, dt),
                .y_out = matmulArg(SteelFusedRoute, .buffer_wo, true, dt),
            }),
            .kernels = .init(.{ .fused = &fused_names, .fused_nax = &fused_nax_names }),
            .dims = matmulDims,
        };
        pub const steel_thin_contract: op_contract.OpContract(MatmulArg, SteelThinRoute, MatmulDims, MatmulDims) = .{
            .args = .init(.{
                .a = matmulArg(SteelThinRoute, .buffer_ro, true, dt),
                .b = matmulArg(SteelThinRoute, .buffer_ro, true, dt),
                .c = matmulArg(SteelThinRoute, .buffer_ro, false, dt),
                .y_out = matmulArg(SteelThinRoute, .buffer_wo, true, dt),
            }),
            .kernels = .init(.{ .thin_nax = &thin_names }),
            .dims = matmulDims,
        };
        /// First pass of split-K: the partial products are float32 for every element type.
        pub const steel_splitk_contract: op_contract.OpContract(MatmulArg, SteelSplitKRoute, MatmulDims, MatmulDims) = .{
            .args = .init(.{
                .a = matmulArg(SteelSplitKRoute, .buffer_ro, true, dt),
                .b = matmulArg(SteelSplitKRoute, .buffer_ro, true, dt),
                .c = matmulArg(SteelSplitKRoute, .buffer_ro, false, dt),
                .y_out = matmulArg(SteelSplitKRoute, .buffer_wo, true, .float32),
            }),
            .kernels = .init(.{ .splitk = &splitk_names, .splitk_nax = &splitk_nax_names }),
            .dims = matmulDims,
        };
        pub const steel_accum_contract: op_contract.OpContract(SteelAccumArg, SteelAccumRoute, SteelAccumDims, SteelAccumDims) = .{
            .args = .init(.{
                .partials = matmulArg(SteelAccumRoute, .buffer_ro, true, .float32),
                .c = matmulArg(SteelAccumRoute, .buffer_ro, false, dt),
                .y_out = matmulArg(SteelAccumRoute, .buffer_wo, true, dt),
            }),
            .kernels = .init(.{ .accum = &.{accum_name}, .accum_axpby = &.{accum_axpby_name} }),
            .dims = steelAccumDims,
        };

        const gemv_wide_names: []const [:0]const u8 = blk: {
            const base = [_][:0]const u8{
                "gemv_wide_" ++ t ++ "_nv2_kl32", "gemv_wide_" ++ t ++ "_nv3_kl32", "gemv_wide_" ++ t ++ "_nv4_kl32",
                "gemv_wide_" ++ t ++ "_nv3_kl16", "gemv_wide_" ++ t ++ "_nv4_kl16",
            };
            if (dtype == .float32) break :blk &base;
            break :blk &(base ++ [_][:0]const u8{ "gemv_wide_" ++ t ++ "_nv5_kl32", "gemv_wide_" ++ t ++ "_nv5_kl16" });
        };
        const gemv_names: [56][:0]const u8 = blk: {
            @setEvalBranchQuota(400_000);
            const gemv_cfgs = [_][6]u32{
                .{ 1, 8, 1, 32, 4, 4 }, .{ 1, 8, 1, 32, 1, 4 }, .{ 1, 1, 8, 4, 4, 4 },  .{ 1, 1, 8, 4, 1, 4 },
                .{ 4, 1, 1, 32, 1, 4 }, .{ 4, 1, 1, 32, 4, 4 }, .{ 8, 1, 1, 32, 4, 4 },
            };
            const gemv_t_cfgs = [_][6]u32{
                .{ 1, 2, 8, 4, 4, 1 },  .{ 1, 2, 8, 4, 4, 4 },  .{ 1, 4, 8, 4, 4, 4 }, .{ 1, 8, 8, 4, 4, 4 },
                .{ 1, 16, 8, 4, 4, 4 }, .{ 1, 16, 4, 8, 4, 4 }, .{ 4, 2, 8, 4, 4, 4 },
            };
            var out: [56][:0]const u8 = undefined;
            var i: usize = 0;
            for ([_][]const u8{ "gemv_", "gemv_t_" }, [_][]const [6]u32{ &gemv_cfgs, &gemv_t_cfgs }) |prefix, cfgs| {
                for (cfgs) |c| {
                    for ([_]u32{ 0, 1 }) |nc| {
                        for ([_]u32{ 0, 1 }) |ax| {
                            out[i] = std.fmt.comptimePrint(
                                "{s}" ++ t ++ "_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_nc{d}_axpby{d}",
                                .{ prefix, c[0], c[1], c[2], c[3], c[4], c[5], nc, ax },
                            );
                            i += 1;
                        }
                    }
                }
            }
            break :blk out;
        };
        pub const gemv_contract: op_contract.OpContract(MatmulArg, GemvRoute, MatmulDims, MatmulDims) = .{
            .args = .init(.{
                .a = matmulArg(GemvRoute, .buffer_ro, true, dt),
                .b = matmulArg(GemvRoute, .buffer_ro, true, dt),
                .c = matmulArg(GemvRoute, .buffer_ro, false, dt),
                .y_out = matmulArg(GemvRoute, .buffer_wo, true, dt),
            }),
            .kernels = .init(.{ .gemv = &gemv_names, .gemv_wide = gemv_wide_names }),
            .dims = matmulDims,
        };
        pub const dot_contract: op_contract.OpContract(DotArg, DotRoute, DotDims, DotDims) = .{
            .args = .init(.{
                .a = matmulArg(DotRoute, .buffer_ro, true, dt),
                .b = matmulArg(DotRoute, .buffer_ro, true, dt),
                .partials = matmulArg(DotRoute, .buffer_wo, true, .float32),
            }),
            .kernels = .init(.{ .dot = &.{"dot_product_" ++ t ++ "_it32_tg512_sg16"} }),
            .dims = dotDims,
        };
    };
}

const Complex64FusedRoute = enum { fused };
const Complex64SplitKRoute = enum { splitk };
const Complex64GemvRoute = enum { gemv };

pub const Complex64MatmulContracts = struct {
    const dt = ext.DType.uint64;
    const fused_names = steelNames("steel_gemm_fused_{s}_complex64_complex64_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", &.{
        .{ 64, 64, 16, 2, 2 }, .{ 64, 64, 16, 1, 2 }, .{ 64, 32, 32, 2, 2 }, .{ 32, 64, 16, 1, 2 }, .{ 32, 32, 16, 2, 2 }, .{ 64, 32, 8, 4, 1 },
    });
    const splitk_names: [64][:0]const u8 = blk: {
        @setEvalBranchQuota(400_000);
        var out: [64][:0]const u8 = undefined;
        var i: usize = 0;
        for ([_][2]i32{ .{ 16, 16 }, .{ 16, 32 }, .{ 32, 16 }, .{ 32, 32 } }) |s| {
            for (TRANSPOSES) |tr| {
                for ([_]u8{ 't', 'n' }) |mn_f| {
                    for ([_]u8{ 't', 'n' }) |k_f| {
                        out[i] = std.fmt.comptimePrint(
                            "steel_gemm_splitk_{s}_complex64_complex64_bm{d}_bn{d}_bk16_wm2_wn2_MN_{c}aligned_K_{c}aligned",
                            .{ tr, s[0], s[1], mn_f, k_f },
                        );
                        i += 1;
                    }
                }
            }
        }
        break :blk out;
    };
    const accum_name: [:0]const u8 = "steel_gemm_splitk_accum_complex64_complex64";
    const accum_axpby_name: [:0]const u8 = accum_name ++ "_axbpy";
    const gemv_names: [56][:0]const u8 = blk: {
        @setEvalBranchQuota(400_000);
        const gemv_cfgs = [_][6]u32{
            .{ 1, 8, 1, 32, 4, 4 }, .{ 1, 8, 1, 32, 1, 4 }, .{ 1, 1, 8, 4, 4, 4 },  .{ 1, 1, 8, 4, 1, 4 },
            .{ 4, 1, 1, 32, 1, 4 }, .{ 4, 1, 1, 32, 4, 4 }, .{ 8, 1, 1, 32, 4, 4 },
        };
        const gemv_t_cfgs = [_][6]u32{
            .{ 1, 2, 8, 4, 4, 1 },  .{ 1, 2, 8, 4, 4, 4 },  .{ 1, 4, 8, 4, 4, 4 }, .{ 1, 8, 8, 4, 4, 4 },
            .{ 1, 16, 8, 4, 4, 4 }, .{ 1, 16, 4, 8, 4, 4 }, .{ 4, 2, 8, 4, 4, 4 },
        };
        var out: [56][:0]const u8 = undefined;
        var i: usize = 0;
        for ([_][]const u8{ "gemv_", "gemv_t_" }, [_][]const [6]u32{ &gemv_cfgs, &gemv_t_cfgs }) |prefix, cfgs| {
            for (cfgs) |c| {
                for ([_]u32{ 0, 1 }) |nc| {
                    for ([_]u32{ 0, 1 }) |ax| {
                        out[i] = std.fmt.comptimePrint(
                            "{s}complex64_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_nc{d}_axpby{d}",
                            .{ prefix, c[0], c[1], c[2], c[3], c[4], c[5], nc, ax },
                        );
                        i += 1;
                    }
                }
            }
        }
        break :blk out;
    };
    pub const steel_fused_contract: op_contract.OpContract(MatmulArg, Complex64FusedRoute, MatmulDims, MatmulDims) = .{
        .args = .init(.{
            .a = matmulArg(Complex64FusedRoute, .buffer_ro, true, dt),
            .b = matmulArg(Complex64FusedRoute, .buffer_ro, true, dt),
            .c = matmulArg(Complex64FusedRoute, .buffer_ro, false, dt),
            .y_out = matmulArg(Complex64FusedRoute, .buffer_wo, true, dt),
        }),
        .kernels = .init(.{ .fused = &fused_names }),
        .dims = matmulDims,
    };
    pub const steel_splitk_contract: op_contract.OpContract(MatmulArg, Complex64SplitKRoute, MatmulDims, MatmulDims) = .{
        .args = .init(.{
            .a = matmulArg(Complex64SplitKRoute, .buffer_ro, true, dt),
            .b = matmulArg(Complex64SplitKRoute, .buffer_ro, true, dt),
            .c = matmulArg(Complex64SplitKRoute, .buffer_ro, false, dt),
            .y_out = matmulArg(Complex64SplitKRoute, .buffer_wo, true, dt),
        }),
        .kernels = .init(.{ .splitk = &splitk_names }),
        .dims = matmulDims,
    };
    pub const steel_accum_contract: op_contract.OpContract(SteelAccumArg, SteelAccumRoute, SteelAccumDims, SteelAccumDims) = .{
        .args = .init(.{
            .partials = matmulArg(SteelAccumRoute, .buffer_ro, true, dt),
            .c = matmulArg(SteelAccumRoute, .buffer_ro, false, dt),
            .y_out = matmulArg(SteelAccumRoute, .buffer_wo, true, dt),
        }),
        .kernels = .init(.{ .accum = &.{accum_name}, .accum_axpby = &.{accum_axpby_name} }),
        .dims = steelAccumDims,
    };
    pub const gemv_contract: op_contract.OpContract(MatmulArg, Complex64GemvRoute, MatmulDims, MatmulDims) = .{
        .args = .init(.{
            .a = matmulArg(Complex64GemvRoute, .buffer_ro, true, dt),
            .b = matmulArg(Complex64GemvRoute, .buffer_ro, true, dt),
            .c = matmulArg(Complex64GemvRoute, .buffer_ro, false, dt),
            .y_out = matmulArg(Complex64GemvRoute, .buffer_wo, true, dt),
        }),
        .kernels = .init(.{ .gemv = &gemv_names }),
        .dims = matmulDims,
    };
};

const SteelAccumArg = enum { partials, c, y_out };
const SteelAccumRoute = enum { accum, accum_axpby };
const SteelAccumDims = struct { m: i32, n: i32, split_k: u32, bias: ?AddMMBias };

fn steelAccumDims(facts: *const op_contract.Facts(SteelAccumArg), d: SteelAccumDims) op_contract.Error!op_contract.Need(SteelAccumArg, SteelAccumDims) {
    if (d.m < 1 or d.n < 1 or d.split_k < 2) return error.InvalidShape;
    const c_elems: u64 = if (d.bias) |bias| blk: {
        const cf = facts.get(.c) orelse return error.InvalidShape;
        const single = BatchDims.one;
        try checkMatmulAccess(cf, &single, &single.c, d.m, d.n, bias.ldc, bias.fdc);
        break :blk try op_contract.checkedElemCount(cf);
    } else 0;
    const mn = try op_contract.checkedMulU64(@intCast(d.m), @intCast(d.n));
    return .{
        .dims = d,
        .elems = .init(.{ .partials = try op_contract.checkedMulU64(mn, d.split_k), .c = c_elems, .y_out = mn }),
    };
}

/// MLX's `get_block_dims(N, M, 1)`.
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

pub const MatmulEncodeArgs = struct {
    batch: BatchDims,
    batch_size: u32,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldd: ?i32 = null,
    batch_stride_d: ?i64 = null,
    transpose_a: bool,
    transpose_b: bool,
    bias: ?AddMMBias = null,
    fn dims(self: MatmulEncodeArgs, split_k: u32, uses_c: bool) MatmulDims {
        return .{
            .batch = self.batch,
            .batch_size = self.batch_size,
            .m = self.m,
            .n = self.n,
            .k = self.k,
            .lda = self.lda,
            .ldb = self.ldb,
            .transpose_a = self.transpose_a,
            .transpose_b = self.transpose_b,
            .split_k = split_k,
            .bias = if (uses_c) self.bias else null,
        };
    }
};

/// Encodes `routeMatmul`'s choice: one fused or thin pass, or split-K and its sum.
pub fn encodeMatmul(
    ctx: *root.Context,
    enc: *ext.Encoder,
    route: MatmulRoute,
    a: ext.Tensor,
    b: ext.Tensor,
    c_opt: ?ext.Tensor,
    partials_opt: ?ext.Tensor,
    y_out: ext.Tensor,
    args: MatmulEncodeArgs,
) ext.Error!void {
    switch (route) {
        .fused, .fused_nax, .thin_nax => |plan| {
            if (plan.use_out_source and (c_opt == null or args.bias == null)) return error.InvalidShape;
            const facts: op_contract.Facts(MatmulArg) = .init(.{
                .a = a.facts(),
                .b = b.facts(),
                .c = if (plan.use_out_source) c_opt.?.facts() else null,
                .y_out = y_out.facts(),
            });
            const dims = args.dims(1, plan.use_out_source);
            const ticket = if (plan.is_complex64) blk: {
                if (route != .fused) return error.InvalidShape;
                break :blk (try op_contract.validate(&Complex64MatmulContracts.steel_fused_contract, .fused, &facts, dims)).ticket();
            } else if (route == .thin_nax) switch (plan.dtype) {
                .float32 => return error.InvalidShape,
                inline .float16, .bfloat16 => |dt| (try op_contract.validate(&MatmulContracts(dt).steel_thin_contract, .thin_nax, &facts, dims)).ticket(),
            } else switch (plan.dtype) {
                inline else => |dt| (try op_contract.validate(&MatmulContracts(dt).steel_fused_contract, if (route == .fused_nax) .fused_nax else .fused, &facts, dims)).ticket(),
            };
            const fc = plan.fnConstants();
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(plan.unit).source, plan.kernel_name.sliceZ(), plan.math_mode, &fc);
            // The thin route leaves its batch fields zero (`matmul.cpp:1077`).
            const thin = plan.has_batch == null;
            const params: GemmParams = .{
                .M = args.m,
                .N = args.n,
                .K = args.k,
                .lda = args.lda,
                .ldb = args.ldb,
                .ldd = args.ldd orelse args.n,
                .tiles_n = plan.tiles_n,
                .tiles_m = plan.tiles_m,
                .batch_stride_a = if (thin) 0 else args.batch.last(&args.batch.a),
                .batch_stride_b = if (thin) 0 else args.batch.last(&args.batch.b),
                .batch_stride_d = if (thin) 0 else (args.batch_stride_d orelse (@as(i64, args.m) * @as(i64, args.n))),
                .swizzle_log = plan.swizzle_log,
                .gemm_k_iterations_aligned = plan.k_iterations,
                .batch_ndim = if (thin) 0 else @intCast(args.batch.ndim),
            };
            try enc.bindSpecializedPipeline(ticket, pso, &fc);
            try enc.setTensorReadOnly(a, 0);
            try enc.setTensorReadOnly(b, 1);
            try enc.setTensor(y_out, 3);
            try enc.setValue(GemmParams, &params, 4);
            if (plan.has_batch orelse false) {
                // The kernel reads a's, b's and c's strides one after the other.
                const nd = args.batch.ndim;
                var strides: [3 * MAX_DIMS]i64 = @splat(0);
                @memcpy(strides[0..nd], args.batch.a[0..nd]);
                @memcpy(strides[nd..][0..nd], args.batch.b[0..nd]);
                @memcpy(strides[2 * nd ..][0..nd], args.batch.c[0..nd]);
                try enc.setValue([MAX_DIMS]i32, &args.batch.shape, 6);
                try enc.setValue([3 * MAX_DIMS]i64, &strides, 7);
            }
            if (plan.use_out_source) {
                const bias = args.bias.?;
                const addmm_params: GemmAddMMParams = .{
                    .ldc = bias.ldc,
                    .fdc = bias.fdc,
                    .batch_stride_c = args.batch.last(&args.batch.c),
                    .alpha = bias.alpha,
                    .beta = bias.beta,
                };
                try enc.setTensorReadOnly(c_opt.?, 2);
                try enc.setValue(GemmAddMMParams, &addmm_params, 5);
            }
            try enc.launchThreadgroups(ticket, plan.grid, plan.group_dims);
        },
        .splitk, .splitk_nax => |plan| {
            const partials = partials_opt orelse return error.InvalidShape;
            if (plan.do_axpby and (c_opt == null or args.bias == null)) return error.InvalidShape;
            const contract_route: SteelSplitKRoute = if (route == .splitk_nax) .splitk_nax else .splitk;
            const accum_route: SteelAccumRoute = if (plan.do_axpby) .accum_axpby else .accum;
            const split_k: u32 = @intCast(plan.split_k_partitions);
            const facts: op_contract.Facts(MatmulArg) = .init(.{ .a = a.facts(), .b = b.facts(), .c = null, .y_out = partials.facts() });
            const accum_facts: op_contract.Facts(SteelAccumArg) = .init(.{
                .partials = partials.facts(),
                .c = if (plan.do_axpby) c_opt.?.facts() else null,
                .y_out = y_out.facts(),
            });
            // Validate and compile both passes before launching the first, so an error leaves
            // the encoder untouched.
            const ticket, const accum_ticket, const accum_kname = if (plan.is_complex64) blk: {
                if (route != .splitk) return error.InvalidShape;
                break :blk .{
                    (try op_contract.validate(&Complex64MatmulContracts.steel_splitk_contract, .splitk, &facts, args.dims(split_k, false))).ticket(),
                    (try op_contract.validate(&Complex64MatmulContracts.steel_accum_contract, accum_route, &accum_facts, .{
                        .m = args.m,
                        .n = args.n,
                        .split_k = split_k,
                        .bias = if (plan.do_axpby) args.bias else null,
                    })).ticket(),
                    if (plan.do_axpby) Complex64MatmulContracts.accum_axpby_name else Complex64MatmulContracts.accum_name,
                };
            } else switch (plan.dtype) {
                inline else => |dt| .{
                    (try op_contract.validate(&MatmulContracts(dt).steel_splitk_contract, contract_route, &facts, args.dims(split_k, false))).ticket(),
                    (try op_contract.validate(&MatmulContracts(dt).steel_accum_contract, accum_route, &accum_facts, .{
                        .m = args.m,
                        .n = args.n,
                        .split_k = split_k,
                        .bias = if (plan.do_axpby) args.bias else null,
                    })).ticket(),
                    if (plan.do_axpby) MatmulContracts(dt).accum_axpby_name else MatmulContracts(dt).accum_name,
                },
            };
            const fc = plan.fnConstants();
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(plan.unit).source, plan.kernel_name.sliceZ(), plan.math_mode, &fc);
            const accum_pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(plan.accum_unit).source, accum_kname, plan.math_mode, &.none);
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
            try enc.bindSpecializedPipeline(ticket, pso, &fc);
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
            if (plan.do_axpby) {
                const bias = args.bias.?;
                try enc.setTensorReadOnly(c_opt.?, 5);
                try enc.setValue(i32, &bias.ldc, 6);
                try enc.setValue(i32, &bias.fdc, 7);
                try enc.setValue(f32, &bias.alpha, 8);
                try enc.setValue(f32, &bias.beta, 9);
            }
            const n_u: u32 = @intCast(args.n);
            const m_u: u32 = @intCast(args.m);
            try enc.launchThreads(accum_ticket, .{ n_u, m_u, 1 }, getBlockDims2d(n_u, m_u, accum_pso.max_tg_threads));
        },
        .invalid => return error.InvalidShape,
    }
}

// ---------------------------------------------------------------------------
// Matrix by vector: `gemv_wide`, `gemv` and `gemv_t`
// ---------------------------------------------------------------------------

const GemvRoute = enum { gemv, gemv_wide };

pub const GemvWideCall = struct {
    dtype: FloatDType,
    m: i32,
    n: i32,
    k: i32,
    batch: BatchDims,
    batch_size: u32,
    /// Leading dimension and byte offset of b (the matrix) and a (the vectors).
    ldb: i32,
    lda: i32,
    b_offset: usize,
    a_offset: usize,
    arch_gen: u32,
    has_c: bool,
};

pub const GemvWidePlan = struct {
    dtype: FloatDType,
    unit: metal_units.UnitId,
    math_mode: root.MathMode,
    vecs_per_tg: u32,
    k_lanes: u32,
    has_batch: bool,
    do_axpby: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    pub fn fnConstants(self: GemvWidePlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        fc.putBool(0, self.has_batch) catch unreachable;
        fc.putBool(1, self.do_axpby) catch unreachable;
        return fc;
    }
};

/// `gemv_wide_config` (`matmul.cpp:1466-1532`) for a not transposed and b transposed.
pub fn routeGemvWide(call: GemvWideCall) ?GemvWidePlan {
    if (call.arch_gen < 15) return null;
    if (call.m <= 1 or call.n <= 1 or call.k <= 0 or call.batch_size == 0 or @rem(call.k, 4) != 0) return null;
    const vec4_bytes: usize = 4 * call.dtype.byteSize();
    if (call.b_offset % vec4_bytes != 0 or call.a_offset % vec4_bytes != 0) return null;
    if (@rem(call.ldb, 4) != 0 or @rem(call.lda, 4) != 0) return null;
    for (call.batch.a[0..call.batch.ndim], call.batch.b[0..call.batch.ndim]) |a, b| {
        if (@rem(a, 4) != 0 or @rem(b, 4) != 0) return null;
    }
    const m: u32 = @intCast(call.m);
    const n: u32 = @intCast(call.n);
    const tile_cap: u32 = if (call.dtype == .float32) 4 else 5;
    const passes = root.types.ceilDiv(m, tile_cap);
    if (passes > 3) return null;
    const vecs_per_tg = root.types.ceilDiv(m, passes);
    const k_lanes: u32 = if (passes == 1 or n <= 64) 32 else 16;
    return .{
        .dtype = call.dtype,
        .unit = gemvUnit(call.dtype),
        .math_mode = .mlx_safe,
        .vecs_per_tg = vecs_per_tg,
        .k_lanes = k_lanes,
        .has_batch = call.batch.ndim != 1,
        .do_axpby = call.has_c,
        .grid = .{ if (n >= 65536) 1 else passes, root.types.ceilDiv(n, 4), call.batch_size },
        .group_dims = .{ 32, k_lanes / 8, 1 },
        .kernel_name = KernelName.print("gemv_wide_{s}_nv{d}_kl{d}", .{ typeName(call.dtype), vecs_per_tg, k_lanes }),
    };
}

fn validateGemv(dtype: FloatDType, route: GemvRoute, a: ext.Tensor, b: ext.Tensor, c_opt: ?ext.Tensor, y_out: ext.Tensor, uses_c: bool, args: MatmulEncodeArgs) op_contract.Error!op_contract.Validated(GemvRoute, MatmulDims) {
    if (uses_c and (c_opt == null or args.bias == null)) return error.InvalidShape;
    const facts: op_contract.Facts(MatmulArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .c = if (uses_c) c_opt.?.facts() else null,
        .y_out = y_out.facts(),
    });
    return switch (dtype) {
        inline else => |dt| op_contract.validate(&MatmulContracts(dt).gemv_contract, route, &facts, args.dims(1, uses_c)),
    };
}

/// Encodes `gemv_wide` (`matmul.cpp:1535-1620`): b is the matrix, the rows of a are the vectors.
pub fn encodeGemvWide(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: GemvWidePlan,
    a: ext.Tensor,
    b: ext.Tensor,
    c_opt: ?ext.Tensor,
    y_out: ext.Tensor,
    args: MatmulEncodeArgs,
) ext.Error!void {
    const v = try validateGemv(plan.dtype, .gemv_wide, a, b, c_opt, y_out, plan.do_axpby, args);
    const ticket = v.ticket();
    const fc = plan.fnConstants();
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(plan.unit).source, plan.kernel_name.sliceZ(), plan.math_mode, &fc);
    const batch_ndim: i32 = @intCast(args.batch.ndim);
    try enc.bindSpecializedPipeline(ticket, pso, &fc);
    try enc.setTensorReadOnly(b, 0);
    try enc.setTensorReadOnly(a, 1);
    try enc.setTensor(y_out, 3);
    try enc.setValue(i32, &args.k, 4);
    try enc.setValue(i32, &args.n, 5);
    try enc.setValue(i32, &args.m, 6);
    try enc.setValue(i32, &args.ldb, 7);
    try enc.setValue(i32, &args.lda, 8);
    try enc.setValue(i32, &batch_ndim, 11);
    try enc.setValue([MAX_DIMS]i32, &args.batch.shape, 12);
    try enc.setValue(Strides, &args.batch.a, 13);
    try enc.setValue(Strides, &args.batch.b, 14);
    if (plan.do_axpby) {
        const bias = args.bias.?;
        try enc.setTensorReadOnly(c_opt.?, 2);
        try enc.setValue(f32, &bias.alpha, 9);
        try enc.setValue(f32, &bias.beta, 10);
        try enc.setValue(Strides, &args.batch.c, 15);
        try enc.setValue(i32, &bias.ldc, 16);
        try enc.setValue(i32, &bias.fdc, 17);
    }
    try enc.launchThreadgroups(ticket, plan.grid, plan.group_dims);
}

pub const GemvCall = struct {
    dtype: FloatDType,
    is_complex64: bool = false,
    m: i32,
    n: i32,
    k: i32,
    batch_size: u32,
    batch_ndim: u32 = 1,
    transpose_a: bool,
    transpose_b: bool,
    has_c: bool,
    alpha: f32 = 1.0,
    beta: f32 = 0.0,
};

pub const GemvPlan = struct {
    dtype: FloatDType,
    is_complex64: bool = false,
    unit: metal_units.UnitId,
    math_mode: root.MathMode,
    is_b_matrix: bool,
    transpose_mat: bool,
    do_axpby: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
};

/// `gemv_axbpy` (`matmul.cpp:1250-1412`) for `min(M, N) == 1`.
pub fn routeGemv(call: GemvCall) ?GemvPlan {
    if (call.batch_size == 0 or call.k <= 0 or @min(call.m, call.n) != 1) return null;
    const is_b_matrix = (call.n != 1);
    const transpose_mat = if (is_b_matrix) !call.transpose_b else call.transpose_a;
    const in_vec_len: u32 = @intCast(call.k);
    const out_vec_len: u32 = @intCast(if (is_b_matrix) call.n else call.m);
    const do_axpby = call.has_c and (call.alpha != 1.0 or call.beta != 0.0);

    var bm: u32 = 1;
    var bn: u32 = 1;
    var sm: u32 = 1;
    var sn: u32 = 32;
    var tm: u32 = 4;
    var tn: u32 = 4;
    var n_out_per_tgp: u32 = undefined;
    if (transpose_mat) {
        tn = if (out_vec_len < 4) 1 else 4;
        const large_mat = (in_vec_len >= 8192 and out_vec_len >= 2048);
        const sg_cols: u32 = (if (large_mat) @as(u32, 8) else 4) * tn;
        const n_simdgroups: u64 = @as(u64, call.batch_size) * root.types.ceilDiv(out_vec_len, sg_cols);
        const few_simdgroups = (tn == 4 and in_vec_len >= 256 and n_simdgroups < 128);
        if (large_mat and !few_simdgroups) {
            sm = 4;
            sn = 8;
        } else {
            sm = 8;
            sn = 4;
        }
        if (few_simdgroups and out_vec_len < 1024) {
            bm = 4;
            bn = 2;
        } else if (few_simdgroups and large_mat) {
            bn = 8;
        } else if (out_vec_len >= 2048) {
            bn = 16;
        } else if (out_vec_len >= 512) {
            bn = 4;
        } else {
            bn = 2;
        }
        n_out_per_tgp = bn * sn * tn;
    } else {
        bm = if (out_vec_len >= 4096) 8 else 4;
        if (in_vec_len <= 64) {
            bm = 1;
            sm = 8;
            sn = 4;
        } else if (in_vec_len >= 16 * @as(u64, out_vec_len)) {
            bm = 1;
            bn = 8;
        }
        tm = if (out_vec_len < 4) 1 else 4;
        n_out_per_tgp = bm * sm * tm;
    }

    const tname: []const u8 = if (call.is_complex64) "complex64" else typeName(call.dtype);
    return .{
        .dtype = call.dtype,
        .is_complex64 = call.is_complex64,
        .unit = if (call.is_complex64) .kg_ops_mlx_all_gemv else gemvUnit(call.dtype),
        .math_mode = if (call.is_complex64) .mlx_stock else .mlx_safe,
        .is_b_matrix = is_b_matrix,
        .transpose_mat = transpose_mat,
        .do_axpby = do_axpby,
        .grid = .{ root.types.ceilDiv(out_vec_len, n_out_per_tgp), 1, call.batch_size },
        .group_dims = .{ 32, bn, bm },
        .kernel_name = KernelName.print("gemv_{s}{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_nc{d}_axpby{d}", .{
            if (transpose_mat) "t_" else "",    tname,                 bm, bn, sm, sn, tm, tn,
            @intFromBool(call.batch_ndim != 1), @intFromBool(do_axpby),
        }),
    };
}

/// Encodes `gemv` or `gemv_t` (`matmul.cpp:1376-1412`).
pub fn encodeGemv(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: GemvPlan,
    a: ext.Tensor,
    b: ext.Tensor,
    c_opt: ?ext.Tensor,
    y_out: ext.Tensor,
    args: MatmulEncodeArgs,
) ext.Error!void {
    const ticket = if (plan.is_complex64) blk: {
        if (plan.do_axpby and (c_opt == null or args.bias == null)) return error.InvalidShape;
        const facts: op_contract.Facts(MatmulArg) = .init(.{
            .a = a.facts(),
            .b = b.facts(),
            .c = if (plan.do_axpby) c_opt.?.facts() else null,
            .y_out = y_out.facts(),
        });
        break :blk (try op_contract.validate(&Complex64MatmulContracts.gemv_contract, .gemv, &facts, args.dims(1, plan.do_axpby))).ticket();
    } else (try validateGemv(plan.dtype, .gemv, a, b, c_opt, y_out, plan.do_axpby, args)).ticket();
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(plan.unit).source, plan.kernel_name.sliceZ(), plan.math_mode, &.none);
    const batch_ndim: i32 = @intCast(args.batch.ndim);
    const out_vec_len: i32 = if (plan.is_b_matrix) args.n else args.m;
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(if (plan.is_b_matrix) b else a, 0);
    try enc.setTensorReadOnly(if (plan.is_b_matrix) a else b, 1);
    try enc.setTensor(y_out, 3);
    try enc.setValue(i32, &args.k, 4);
    try enc.setValue(i32, &out_vec_len, 5);
    try enc.setValue(i32, if (plan.is_b_matrix) &args.ldb else &args.lda, 6);
    try enc.setValue(i32, &batch_ndim, 9);
    try enc.setValue([MAX_DIMS]i32, &args.batch.shape, 10);
    try enc.setValue(Strides, if (plan.is_b_matrix) &args.batch.a else &args.batch.b, 11);
    try enc.setValue(Strides, if (plan.is_b_matrix) &args.batch.b else &args.batch.a, 12);
    if (plan.do_axpby) {
        const bias = args.bias.?;
        // Deliberate difference from MLX 0.33.0, which always steps by c's last stride
        // (`matmul.cpp:1408`). For a column that is the wrong one: a column sliced from a wider array
        // has its step in the row stride, and MLX reads other elements. GPU test: "#1369 mlx_addmm adds
        // the right elements of a column c sliced from a wider array".
        const bias_stride: i32 = if (plan.is_b_matrix) bias.fdc else bias.ldc;
        try enc.setTensorReadOnly(c_opt.?, 2);
        try enc.setValue(f32, &bias.alpha, 7);
        try enc.setValue(f32, &bias.beta, 8);
        try enc.setValue(Strides, &args.batch.c, 13);
        try enc.setValue(i32, &bias_stride, 14);
    }
    try enc.launchThreadgroups(ticket, plan.grid, plan.group_dims);
}

// ---------------------------------------------------------------------------
// Vector by vector: `dot_product` (`matmul.cpp:1194-1248`)
// ---------------------------------------------------------------------------

const DotArg = enum { a, b, partials };
const DotRoute = enum { dot };
const DotDims = struct { k: u32 };

const DOT_GROUP_THREADS: u32 = 512;
const DOT_ITEMS_PER_THREAD: u32 = 32;

/// float32 partial sums `encodeDot` writes, one per threadgroup; the caller adds them up.
pub fn dotPartials(k: u32) u32 {
    return root.types.ceilDiv(root.types.ceilDiv(k, DOT_ITEMS_PER_THREAD), DOT_GROUP_THREADS);
}

fn dotDims(facts: *const op_contract.Facts(DotArg), d: DotDims) op_contract.Error!op_contract.Need(DotArg, DotDims) {
    if (d.k == 0 or d.k > std.math.maxInt(i32)) return error.InvalidShape;
    const single = BatchDims.one;
    try checkMatmulAccess(facts.get(.a).?, &single, &single.a, 1, d.k, 0, 1);
    try checkMatmulAccess(facts.get(.b).?, &single, &single.b, 1, d.k, 0, 1);
    return .{ .dims = d, .elems = .init(.{ .a = d.k, .b = d.k, .partials = dotPartials(d.k) }) };
}

pub fn encodeDot(ctx: *root.Context, enc: *ext.Encoder, dtype: FloatDType, a: ext.Tensor, b: ext.Tensor, partials: ext.Tensor, k: u32) ext.Error!void {
    const facts: op_contract.Facts(DotArg) = .init(.{ .a = a.facts(), .b = b.facts(), .partials = partials.facts() });
    const ticket, const kname = switch (dtype) {
        inline else => |dt| .{
            (try op_contract.validate(&MatmulContracts(dt).dot_contract, .dot, &facts, .{ .k = k })).ticket(),
            @as([:0]const u8, "dot_product_" ++ comptime typeName(dt) ++ "_it32_tg512_sg16"),
        },
    };
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(.kg_ops_dot).source, kname, .mlx_safe, &.none);
    const n: i32 = @intCast(k);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(partials, 2);
    try enc.setValue(i32, &n, 3);
    try enc.launchThreads(ticket, .{ dotPartials(k) * DOT_GROUP_THREADS, 1, 1 }, .{ DOT_GROUP_THREADS, 1, 1 });
}

pub const QmmCall = struct {
    mode: QuantMode,
    dtype: FloatDType,
    bits: u32,
    group_size: u32,
    transpose: bool,
    /// True when `nvfp4` carries an explicit float32 scalar `global_scale` (`hgs_1`).
    has_global_scale: bool = false,
    /// Matrix rows per batch entry (`non_batched ? x.size / K : x.shape[-2]`, `quantized.cpp:2626-2629`).
    m: u32,
    n: u32,
    k: u32,
    /// Total batch entries (`out.size / M / N`, `1` when non-batched).
    b: u32 = 1,
    /// Stock MLX `non_batched = (w.ndim() == 2) && x.flags().row_contiguous`.
    non_batched: bool = true,
    /// x's, w's, and scales' byte offsets in their buffers (`x.offset()`, `w.offset()`, `scales.offset()`).
    x_offset: usize,
    w_offset: usize,
    s_offset: usize = 0,
    supports_nax: bool,
    /// Stock MLX `env::enable_tf32()` (defaults to `true` in `mlx/utils.h:193`).
    enable_tf32: bool = true,
    /// Stock MLX `MLX_ENABLE_INT8_QMM` opt-in gate (defaults to `false` in `quantized.cpp:1094`).
    enable_int8_qmm: bool = false,
    /// `Device::get_architecture_gen()` and the last letter of `get_architecture()`: 'g' base and Pro, 's' Max,
    /// 'd' Ultra, 'p' phone.
    arch_gen: u32,
    arch_size: u8,
    gpu_cores: u32,
};

pub const QmmPlan = struct {
    mode: QuantMode = .affine,
    unit: metal_units.UnitId,
    /// Unit owning the split-K accumulation kernel when `transpose and split_k > 1`.
    accum_unit: metal_units.UnitId = SPLITK_ACCUM_UNIT,
    dtype: FloatDType = .bfloat16,
    transpose: bool = true,
    math_mode: root.MathMode,
    /// Above 1, a split-K kernel writes partial sums: float32 ones summed by
    /// `steel_gemm_splitk_accum` when `transpose == true`, and ones of the output dtype summed by
    /// `mlx_sum_axis(axis=-3)` (`qvm_splitk`) when `transpose == false`.
    split_k: u32,
    bits: u32,
    group_size: u32,
    /// True when `biases` slot carries a scalar float32 `nvfp4` `global_scale` (`hgs_1`).
    has_global_scale: bool = false,
    /// True when `b > 1` (`_batch_1` kernel binding `add_strides_and_shapes`).
    batched: bool = false,
    /// Total batch entries (`out.size / M / N`).
    batch_size: u32 = 1,
    /// The kernel takes M in buffer 7 (all but `qmv`, `qmv_fast`, `qmv_quad`, `qvm`, `qvm_splitk`).
    takes_m: bool = true,
    /// False only for `fp_qmv_quad`, which binds `x` at buffer(2) without a `biases`/`global_scale` slot.
    has_third_input: bool = true,
    /// True for `affine_qmv_wide_*` (selects the `qmv_wide` contract instead of the `qmv` contract).
    is_qmv_wide: bool = false,
    /// True for opt-in `affine_qmm_t_int_nax[_splitk]_*` (`MLX_ENABLE_INT8_QMM`, #1501).
    is_int_nax: bool = false,
    /// Threadgroups.
    grid: [3]u32,
    /// Threads per threadgroup.
    group_dims: [3]u32,
    /// `qmm_splitk_nax` copies an x whose offset is not a multiple of 8 (`quantized.cpp:1572-1592`, non-f32 only).
    copy_x: bool,
    kernel_name: KernelName,
    /// The largest weight matrix the kernel can use (`maxWeightBytes`).
    max_weight_bytes: u64 = std.math.maxInt(u64),
    fn checkWeight(self: QmmPlan, n: i32, k: i32) ext.Error!void {
        const bytes = @as(u64, @intCast(n)) * @as(u64, @intCast(k)) * self.bits / 8;
        return op_contract.checkLimit(.{ .count = bytes, .limit = self.max_weight_bytes, .unit = .weight_bytes });
    }

    pub fn isQvmSplitK(self: QmmPlan) bool {
        return !self.transpose and self.split_k > 1;
    }

    pub fn accumKernelName(self: QmmPlan) [:0]const u8 {
        return switch (self.dtype) {
            .float16 => SPLITK_ACCUM_F16_KERNEL,
            .bfloat16 => SPLITK_ACCUM_BF16_KERNEL,
            .float32 => SPLITK_ACCUM_F32_KERNEL,
        };
    }

    pub fn quantizeRowsKernelName(self: QmmPlan) KernelName {
        return KernelName.print("affine_quantize_rows_{s}_gs_{d}_b_{d}", .{
            self.dtype.typeString(),
            self.group_size,
            self.bits,
        });
    }

    pub fn intNaxScratchDims(self: QmmPlan, m_rows: u32, k: u32) ext.Error!struct { x_q: [2]i32, x_s: [3]i32 } {
        if (!self.is_int_nax or self.group_size == 0 or (k % self.group_size) != 0) return ext.Error.InvalidShape;
        const rows_u32 = root.types.ceilDiv(m_rows, 64) * 64;
        const rows_i32 = std.math.cast(i32, rows_u32) orelse return ext.Error.InvalidShape;
        const k_i32 = std.math.cast(i32, k) orelse return ext.Error.InvalidShape;
        const k_groups = std.math.cast(i32, k / self.group_size) orelse return ext.Error.InvalidShape;
        return .{
            .x_q = .{ rows_i32, k_i32 },
            .x_s = .{ rows_i32, 2, k_groups },
        };
    }

    /// Element count of the split-K partial-sum buffer, 0 without an internal split-K scratch buffer.
    pub fn scratchElems(self: QmmPlan, m: u32, n: u32) ext.Error!usize {
        if (self.split_k == 1 or self.isQvmSplitK()) return 0;
        const mn = std.math.mul(usize, m, n) catch return ext.Error.InvalidShape;
        return std.math.mul(usize, mn, self.split_k) catch return ext.Error.InvalidShape;
    }

    /// Bytes of the split-K partial sums, 0 without an internal split-K scratch buffer.
    pub fn scratchBytes(self: QmmPlan, m: u32, n: u32) ext.Error!usize {
        const elems = try self.scratchElems(m, n);
        if (elems == 0) return 0;
        return std.math.mul(usize, elems, @sizeOf(f32)) catch return ext.Error.InvalidShape;
    }
};

pub const QmmRoute = union(enum) {
    stock: QmmPlan,
    /// Fail-closed: Stock MLX selected a kernel choice that is not instantiated in vendored units.
    unavailable: MlxQmmChoice,
};

/// Stock MLX v0.33.0's pure kernel selection (`mlx/backend/metal/quantized.cpp`).
/// Produced by `chooseQmm` with zero knowledge of which kernels are instantiated in Quicksilver.
pub const MlxQmmChoice = union(enum) {
    pub fn unavailableMessage(self: MlxQmmChoice) []const u8 {
        return switch (self) {
            .unsupported => "stock quantized_matmul kernel unavailable: unsupported route",
            .qmm_int_nax => "stock quantized_matmul kernel unavailable: qmm_int_nax",
            .qmm_n_nax => "stock quantized_matmul kernel unavailable: qmm_n_nax",
            else => "stock quantized_matmul kernel unavailable",
        };
    }
    /// Outside affine QMM (non-affine mode, zero dim, or unsupported group_size/bits).
    unsupported,
    /// `affine_qmv_quad` (`quantized.cpp:2426-2431`): `K == 64` or `K == 128`, power-of-two bits.
    qmv_quad,
    /// `affine_qmv_wide` (`quantized.cpp:545-588`): `M >= 2`, `arch_gen >= 15`, `nv in 2..8`.
    qmv_wide: struct { vecs_per_tg: u32 },
    /// `affine_qmv_fast` (`quantized.cpp:481-512`): `K % qmv_fast_k_alignment(bits) == 0`.
    /// On M5 Max (`arch_gen == 17`, `arch_size == 's'`), `nvfp4` with `N >= 4096` selects
    /// `results_per_simdgroup = 2` (`bn = 4`) (`quantized.cpp:492-497`).
    qmv_fast: struct { partial_rows: bool, results_per_simdgroup: u32 = 4 },
    /// `affine_qmv` (`quantized.cpp:481-512`): `K % qmv_fast_k_alignment(bits) != 0`.
    qmv,
    /// `affine_qmv_nax` (`quantized.cpp:641-694, 728-809`): NAX `wk=8, bn=32`, f16/bf16, `bits >= 3`.
    qmv_nax,
    /// `{affine,mxfp8,mxfp4}_qmv_mma` (`quantized.cpp:641-694, 728-809`): non-NAX `wk in {4,8}, bn in {16,32}, tm in {1,2}`.
    qmv_mma: struct { wk: u32 = 4, bn: u32, tm: u32 },
    /// `affine_qmm_t_int_nax` (`quantized.cpp:1094-1169`): opt-in `MLX_ENABLE_INT8_QMM` path.
    qmm_int_nax: struct { split_k: u32 },
    /// `qmm_splitk_nax` (`quantized.cpp:1525-1712`): NAX split-K (`split_k > 1`) or single-partition
    /// staged NAX (`split_k == 1`, still copies unaligned `x` for non-f32).
    qmm_t_nax_splitk: struct { split_k: u32, staged: bool, bm: u32, copy_x: bool },
    /// `qmm_nax` (`quantized.cpp:1022-1131, 1419-1442`).
    qmm_t_nax: struct { staged: bool, bm: u32, aligned_n: bool },
    /// `qmm_splitk` (`quantized.cpp:1749-1826`): non-NAX split-K (`split_k > 1`).
    qmm_t_splitk: struct { split_k: u32, aligned_n: bool },
    /// `qmm` (`quantized.cpp:1350-1425`): non-NAX `transpose = true` (`bm=bn=32`, or `64` for f16 `mxfp4`).
    qmm_t: struct { aligned_n: bool, bm: u32 = 32, bn: u32 = 32 },
    /// `qmm_n_nax` (`quantized.cpp:1043-1131, 1420-1424`): `transpose = false, M >= 4`, NAX.
    qmm_n_nax,
    /// `qmm_n` (`quantized.cpp:1442-1522`): `transpose = false, M >= 4`, non-NAX.
    qmm_n,
    /// `qvm` (`quantized.cpp:948-1019`): `transpose = false, M < 4, K < 1024`.
    qvm,
    /// `qvm_splitk` (`quantized.cpp:811-946`): `transpose = false, M < 4, K >= 1024`.
    qvm_splitk: struct { split_k: u32 },
};

/// Pack factor of `qmv_fast_k_alignment` (`quantized.cpp:151-153`, `quantized.h:18, 647`)
/// for every bit width in the table (`2, 3, 4, 5 -> 512`; `6, 8 -> 256`).
pub fn qmvFastKAlignment(bits: u32) u32 {
    const pack: u32 = switch (bits) {
        3, 5 => 8,
        6 => 4,
        else => 32 / bits,
    };
    const packs_per_thread: u32 = if (bits == 2) 1 else 2;
    return pack * packs_per_thread * 32;
}

/// Stock's `use_qmv_mma` (`quantized.cpp:635-705`) for affine and floating-point modes.
fn useQmvMma(call: QmmCall) bool {
    const ultra = call.arch_size == 'd';
    const is_affine = call.mode == .affine;
    const min_rows: u32 = if (is_affine and !call.supports_nax)
        (if (ultra or call.arch_gen >= 15) 4 else 3)
    else if (is_affine and call.bits == 4)
        4
    else
        6;
    if (call.m < min_rows or call.k % 128 != 0) return false;
    const x_align: usize = 8 * @as(usize, call.dtype.byteSize());
    if (call.x_offset % x_align != 0 or call.w_offset % 16 != 0 or call.s_offset % 2 != 0) return false;
    if (is_affine) {
        if (call.bits < 2 or call.bits == 7) return false;
        if (call.supports_nax) {
            // quantized.cpp:668: affine_qmv_nax only supports float16 and bfloat16 (never float32).
            if (call.dtype == .float32) return false;
            return call.bits >= 3 and call.n >= 512 and call.k >= 1024 and call.n % 32 == 0;
        }
        if (ultra and call.arch_gen >= 15) return call.n >= 4096 and call.k >= 4096 and call.n % 16 == 0;
        const min_nk = @as(u64, 1) << (if (call.arch_gen >= 15) 20 else 21);
        return call.n >= 512 and call.k >= 512 and @as(u64, call.n) * call.k >= min_nk and call.n % 16 == 0;
    } else {
        // quantized.cpp:687-703: fp quantization (`mxfp8`, `mxfp4`, `nvfp4`).
        if (call.supports_nax) {
            const nvfp4_wide = (call.mode == .nvfp4) and
                (call.m < 8 or (call.m < 12 and @as(u64, call.m) * call.n < 16384));
            const min_size: u32 = if (nvfp4_wide) 2048 else 1024;
            return (call.enable_tf32 or call.dtype != .float32) and call.n >= min_size and call.k >= min_size and call.n % 32 == 0;
        }
        if (ultra) return call.n >= 4096 and call.k >= 4096 and call.n % 16 == 0;
        return call.n >= 512 and call.k >= 512 and @as(u64, call.n) * call.k >= (@as(u64, 1) << 22) and call.n % 16 == 0;
    }
}

/// Stock's `get_qmv_batch_limit` (`quantized.cpp:89-149`): from this many rows a call is a matrix product.
pub fn getQmvBatchLimit(k: u32, n: u32, arch_gen: u32, arch_size: u8) u32 {
    const size: usize = if (k <= 2048 and n <= 2048) 0 else if (k <= 4096 and n <= 4096) 1 else 2;
    if (arch_size == 'd') return ([_]u32{ 32, 18, 12 })[size];
    if (arch_gen >= 17) return ([_]u32{ 33, 25, 13 })[size];
    if (arch_gen >= 15) return ([_]u32{ 13, 15, 13 })[size];
    if (arch_gen >= 13) return ([_]u32{ 14, 10, if (arch_gen == 13 and arch_size == 's') 7 else 6 })[size];
    return ([_]u32{ 18, 12, 10 })[size];
}

/// Stock's `use_qmm_t_nax_staged` (`quantized.cpp:1022-1025`): float16/bfloat16 only (never float32).
fn useQmmTNaxStaged(call: QmmCall, align_x: bool) bool {
    return (call.n % 64 == 0) and (call.dtype != .float32) and ((call.x_offset % 8 == 0) or align_x);
}

/// Stock's `use_qmm_int_nax` (`quantized.cpp:1134-1149`): opt-in `MLX_ENABLE_INT8_QMM`,
/// bfloat16, bits in {4, 6, 8}, group_size >= 64, K % 64 == 0, N % 64 == 0, x_offset % 16 == 0.
fn useQmmIntNax(call: QmmCall, use_nax: bool) bool {
    if (!call.enable_int8_qmm or !use_nax) return false;
    if (call.dtype != .bfloat16 or call.group_size < 64) return false;
    if (call.bits != 4 and call.bits != 6 and call.bits != 8) return false;
    if (call.k % 64 != 0 or call.n % 64 != 0 or call.x_offset % 16 != 0) return false;
    const tiles: u64 = (@as(u64, call.n) / 64) * @as(u64, root.types.ceilDiv(call.m, 64));
    const eff_cores: u64 = if (call.gpu_cores > 0) call.gpu_cores else 16;
    return call.m >= 32 and 2 * tiles >= 3 * eff_cores;
}

/// Stock's `qmm_int_nax_k_partitions` (`quantized.cpp:1199-1210`).
fn qmmIntNaxKPartitions(call: QmmCall) u32 {
    const tiles: u64 = (@as(u64, call.n) / 64) * @as(u64, root.types.ceilDiv(call.m, 64));
    const k_align: u32 = @max(64, call.group_size);
    const max_tgs: u64 = if (call.gpu_cores > 0) 4 * @as(u64, call.gpu_cores) else 64;
    var split_k: u32 = 1;
    while (split_k < 8 and
        tiles * @as(u64, split_k) * 2 <= max_tgs and
        (call.k % (split_k * 2 * k_align)) == 0 and
        (call.k / (split_k * 2)) >= 256)
    {
        split_k *= 2;
    }
    return split_k;
}

/// Stock's `use_qmm_nax_splitk` (`quantized.cpp:1525-1538`).
fn useQmmNaxSplitK(use_nax: bool, m: u32, n: u32, k: u32, group_size: u32) bool {
    if (!use_nax or (n % 64) != 0 or (k % 64) != 0 or (k % group_size) != 0) return false;
    const bm: u32 = if (m <= 32) 32 else 64;
    const tiles: u64 = (@as(u64, n) / 64) * @as(u64, root.types.ceilDiv(m, bm));
    return (tiles * 2 <= 256) and ((k % (2 * @max(64, group_size))) == 0);
}

/// Stock's `qmm_nax_k_partitions` (`quantized.cpp:1540-1555`).
fn qmmNaxKPartitions(cores: u32, m: u32, n: u32, k: u32, group_size: u32) u32 {
    const tiles: u64 = (@as(u64, n) / 64) * @as(u64, root.types.ceilDiv(m, 64));
    const k_align: u32 = @max(64, group_size);
    var max_tgs: u64 = 256;
    if (cores > 0) {
        max_tgs = @min(@as(u64, 256), (6 * @as(u64, cores) * @max(@as(u64, k), 2048)) / 2048);
    }
    var split_k: u32 = 1;
    while (split_k < 4 and
        tiles * @as(u64, split_k) * 2 <= max_tgs and
        (k % (split_k * 2 * k_align)) == 0 and
        (k / (split_k * 2)) >= 256)
    {
        split_k *= 2;
    }
    return split_k;
}

/// Stock's non-NAX `qmm_splitk` partition count (`quantized.cpp:1749-1772`).
fn qmmSplitKPartitions(m: u32, n: u32, k: u32, group_size: u32) u32 {
    const tgs: u64 = @as(u64, root.types.ceilDiv(n, 32)) * root.types.ceilDiv(m, 32);
    const k_align: u32 = @max(group_size, 32);
    var split_k: u64 = @min(@max(1, 512 / tgs), k / k_align);
    while (split_k > 1 and k % (split_k * k_align) != 0) split_k -= 1;
    return @intCast(split_k);
}

fn qmmPlainUnit(dtype: FloatDType) metal_units.UnitId {
    return switch (dtype) {
        .float16 => .kg_gather_quantized_qmm_f16,
        .bfloat16 => .kg_gather_quantized_qmm,
        .float32 => .kg_gather_quantized_qmm_f32,
    };
}

fn qmvPlainUnit(dtype: FloatDType) metal_units.UnitId {
    return switch (dtype) {
        .float16 => .kg_gather_quantized_qmv_f16,
        .bfloat16 => .kg_gather_quantized_qmv_bf16,
        .float32 => .kg_gather_quantized_qmv_f32,
    };
}

fn qmmNaxUnit(dtype: FloatDType) metal_units.UnitId {
    return switch (dtype) {
        .float16 => .kg_gather_quantized_qmm_f16_nax,
        .bfloat16 => .kg_gather_quantized_qmm_nax,
        .float32 => .kg_gather_quantized_qmm_f32_nax,
    };
}

fn qmmAccumUnit(dtype: FloatDType) metal_units.UnitId {
    return switch (dtype) {
        .float16 => .kg_gather_quantized_qmm_f16,
        .bfloat16 => SPLITK_ACCUM_UNIT,
        .float32 => .kg_gather_quantized_qmm_f32,
    };
}

/// Layer 1 helper: stock MLX v0.33.0 `dispatch_qmv` (`quantized.cpp:2321-2362`) for a 2-D `w`.
fn chooseQmv(call: QmmCall) MlxQmmChoice {
    // quantized.cpp:2427-2431: `qmv_quad`, for power-of-two bits only and without `global_scale`.
    if ((call.k == 128 or (call.k == 64 and call.bits >= 2)) and std.math.isPowerOfTwo(call.bits) and !call.has_global_scale) {
        return .qmv_quad;
    }
    // quantized.cpp:547-570: affine `qmv_wide` from gen 15 on (`tile_cap = 8`); fp on every gen (`tile_cap = 5`).
    if (call.m >= 2 and (call.mode.isFp() or call.arch_gen >= 15)) {
        const tile_cap: u32 = if (call.mode.isFp()) 5 else 8;
        const n_tiles = root.types.ceilDiv(call.m, tile_cap);
        const vecs_per_tg = root.types.ceilDiv(call.m, n_tiles);
        return .{ .qmv_wide = .{ .vecs_per_tg = vecs_per_tg } };
    }
    // quantized.cpp:481-512: `qmv_fast` when `K % qmv_fast_k_alignment(bits) == 0`, else `qmv`.
    if (call.k % qmvFastKAlignment(call.bits) == 0) {
        const use_narrow_qmv = call.mode == .nvfp4 and call.n >= 4096 and call.arch_gen == 17 and call.arch_size == 's';
        return .{ .qmv_fast = .{
            .partial_rows = call.n % 8 != 0,
            .results_per_simdgroup = if (use_narrow_qmv) 2 else 4,
        } };
    }
    return .qmv;
}

/// Stock's `use_fp4_half_loader` (`quantized.cpp:1350-1352`) and 64x64 non-NAX tile selection (`:1388-1399`).
fn fpQmmNonNaxTile(call: QmmCall) u32 {
    const fp4_half_loader = call.bits == 4 and call.transpose and
        ((call.mode == .mxfp4 and call.dtype == .float16) or
            (call.mode == .nvfp4 and (call.dtype == .float16 or call.dtype == .bfloat16)));
    if (fp4_half_loader) {
        const ultra = call.arch_size == 'd';
        const pad_free = (root.types.ceilDiv(call.m, 32) % 2) == 0;
        const pad_ok = call.m > (if (call.arch_gen < 15 and !ultra) @as(u32, 256) else @as(u32, 2048));
        const tgs_64: u64 = @as(u64, root.types.ceilDiv(call.n, 64)) * @as(u64, root.types.ceilDiv(call.m, 64));
        const min_tgs_64: u64 = if (ultra) 1024 else 160;
        if ((pad_free or pad_ok) and tgs_64 >= min_tgs_64) return 64;
    }
    return 32;
}

/// Layer 1: pure one-to-one port of stock MLX v0.33.0 `QuantizedMatmul::eval_gpu` /
/// `dispatch_qmm_t` / `dispatch_qmv` / `dispatch_qmm_n` (`mlx/backend/metal/quantized.cpp`).
/// Knows nothing about which Metal units or kernels are instantiated in Quicksilver.
pub fn chooseQmm(call: QmmCall) MlxQmmChoice {
    if (call.b == 0 or call.m == 0 or call.n == 0 or call.k == 0) return .unsupported;
    if (call.has_global_scale and call.mode != .nvfp4) return .unsupported;
    switch (call.mode) {
        .affine => {
            if (call.group_size != 32 and call.group_size != 64 and call.group_size != 128) return .unsupported;
            switch (call.bits) {
                1, 2, 3, 4, 5, 6, 8 => {},
                else => return .unsupported,
            }
        },
        .mxfp8 => {
            if (call.group_size != 32 or call.bits != 8) return .unsupported;
        },
        .mxfp4 => {
            if (call.group_size != 32 or call.bits != 4) return .unsupported;
        },
        .nvfp4 => {
            if (call.group_size != 16 or call.bits != 4) return .unsupported;
        },
    }

    const use_nax = call.supports_nax and (call.enable_tf32 or call.dtype != .float32);

    // quantized.cpp:2505-2548, 1369: non-transposed quantized matmul.
    if (!call.transpose) {
        if (call.m >= 4) {
            // quantized.cpp:1369: `has_nax_kernel = is_nax_available() && (transpose || mode == "affine")`.
            if (use_nax and call.mode == .affine and call.k % 64 == 0 and call.n % 64 == 0) return .qmm_n_nax;
            return .qmm_n;
        }
        if (call.k < 1024) return .qvm;
        return .{ .qvm_splitk = .{ .split_k = if (call.k > 8192) 32 else 8 } };
    }

    // quantized.cpp:2385-2389, 720-733: qmv_mma / qmv_nax for up to 16 rows (non-batched only).
    if (call.non_batched and call.b == 1 and call.m <= 16 and useQmvMma(call)) {
        if (call.supports_nax) return .qmv_nax;
        const wk: u32 = if (call.mode.isFp() and call.arch_gen >= 15) 8 else 4;
        const tm: u32 = if (call.m > 8) 2 else 1;
        const bn: u32 = if (call.mode == .affine and call.arch_gen < 15 and tm == 1 and call.n % 32 == 0) 32 else 16;
        return .{ .qmv_mma = .{ .wk = wk, .bn = bn, .tm = tm } };
    }

    // quantized.cpp:1094-1169: opt-in int8 activation NAX route (`MLX_ENABLE_INT8_QMM`, affine only, non-batched).
    if (call.non_batched and call.b == 1 and call.mode == .affine and useQmmIntNax(call, use_nax)) {
        return .{ .qmm_int_nax = .{ .split_k = qmmIntNaxKPartitions(call) } };
    }

    const vector_limit = getQmvBatchLimit(call.k, call.n, call.arch_gen, call.arch_size);
    const can_nax_splitk = call.b == 1 and useQmmNaxSplitK(use_nax, call.m, call.n, call.k, call.group_size);
    // quantized.cpp:2518-2520: mid-row NAX split-K route requires `non_batched`.
    const mid_rows = call.non_batched and call.m >= 8 and call.m < vector_limit and @as(u64, call.m) * call.n >= 16384 and can_nax_splitk;
    if (call.m < vector_limit and !mid_rows) return chooseQmv(call);

    // quantized.cpp:2539: in the `M >= vector_limit` branch, `qmm_splitk` (which tries NAX split-K
    // first, then non-NAX split-K) keys on `out.size() / M / N == 1` (`call.b == 1`), not `non_batched`.
    if (can_nax_splitk) {
        // quantized.cpp:1512-1645: qmm_splitk_nax; non-f32 copies x when x_offset % 8 != 0.
        const split_k = qmmNaxKPartitions(call.gpu_cores, call.m, call.n, call.k, call.group_size);
        const staged = useQmmTNaxStaged(call, true);
        const bm: u32 = if (staged or call.m > 32) 64 else 32;
        const copy_x = (call.dtype != .float32) and (call.x_offset % 8 != 0);
        return .{ .qmm_t_nax_splitk = .{ .split_k = split_k, .staged = staged, .bm = bm, .copy_x = copy_x } };
    }

    // quantized.cpp:1646-1755: non-NAX split-K when `B == 1` and it picks more than one partition.
    if (call.b == 1) {
        const split_k = qmmSplitKPartitions(call.m, call.n, call.k, call.group_size);
        if (split_k > 1) return .{ .qmm_t_splitk = .{ .split_k = split_k, .aligned_n = call.n % 32 == 0 } };
    }

    // quantized.cpp:1369-1375: qmm takes the NAX kernel when K is a multiple of 64.
    if (use_nax and call.k % 64 == 0) {
        const staged = useQmmTNaxStaged(call, false);
        const bm: u32 = if (staged or call.m > 32) 64 else 32;
        return .{ .qmm_t_nax = .{ .staged = staged, .bm = bm, .aligned_n = call.n % 64 == 0 } };
    }
    const tile = fpQmmNonNaxTile(call);
    return .{ .qmm_t = .{ .aligned_n = call.n % tile == 0, .bm = tile, .bn = tile } };
}

/// Layer 2: maps MLX's exact `MlxQmmChoice` to an instantiated vendored kernel plan (`.stock`)
/// or fails closed (`.unavailable`) when that choice is unsupported.
/// Never changes MLX's choice.
/// - `affine`: covers all three float dtypes (`float16`, `bfloat16`, `float32`), `bits in {1,2,3,4,5,6,8}`,
///   batched (`b > 1`) and non-batched (`b == 1`) across NAX (including opt-in `qmm_int_nax`) and non-NAX.
/// - `mxfp8` / `mxfp4` / `nvfp4`: covers all NAX and non-NAX, batched and unbatched, `hgs_0`/`hgs_1`
///   routes via `.kg_ops_mlx_all_fp_quantized{,_nax}` (no silent fallback).
pub fn mapQmmChoice(call: QmmCall, choice: MlxQmmChoice) QmmRoute {
    if (choice == .unsupported) return .{ .unavailable = choice };
    const batched = call.b > 1;
    const batch_int: u32 = @intFromBool(batched);
    if (call.mode.isFp()) {
        const hgs: u32 = @intFromBool(call.has_global_scale);
        return switch (choice) {
            .unsupported, .qmm_int_nax, .qmm_n_nax => .{ .unavailable = choice },
            .qmv_nax => .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized_nax,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = false,
                .batch_size = 1,
                .grid = .{ call.n / 32, 1, 1 },
                .group_dims = .{ 32, 8, 1 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmv_nax_{s}_gs_{d}_b_{d}_hgs_{d}_wk_8_bn_32", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                }),
            } },
            .qmm_t_nax_splitk => |sk| blk_nsk: {
                const wm: u32 = if (sk.staged) 4 else 2;
                const wn: u32 = if (sk.staged) 1 else 2;
                break :blk_nsk .{ .stock = .{
                    .mode = call.mode,
                    .unit = .kg_ops_mlx_all_fp_quantized_nax,
                    .accum_unit = qmmAccumUnit(call.dtype),
                    .dtype = call.dtype,
                    .math_mode = .mlx_stock,
                    .split_k = sk.split_k,
                    .bits = call.bits,
                    .group_size = call.group_size,
                    .has_global_scale = call.has_global_scale,
                    .batched = false,
                    .batch_size = 1,
                    .grid = .{ root.types.ceilDiv(call.n, 64), root.types.ceilDiv(call.m, sk.bm), sk.split_k },
                    .group_dims = if (sk.staged) .{ 32 * wm, 1, 1 } else .{ 32, wn, wm },
                    .copy_x = sk.copy_x,
                    .kernel_name = KernelName.print("{s}_qmm_t_nax{s}_{s}_gs_{d}_b_{d}_hgs_{d}_alN_1_batch_0_bm_{d}_bn_64_wm_{d}_wn_{d}", .{
                        call.mode.prefix(),
                        if (sk.split_k > 1) "_splitk" else "",
                        call.dtype.typeString(),
                        call.group_size,
                        call.bits,
                        hgs,
                        sk.bm,
                        wm,
                        wn,
                    }),
                } };
            },
            .qmm_t_nax => |nx| blk_ntx: {
                const wm: u32 = if (nx.staged) 4 else 2;
                const wn: u32 = if (nx.staged) 1 else 2;
                break :blk_ntx .{ .stock = .{
                    .mode = call.mode,
                    .unit = .kg_ops_mlx_all_fp_quantized_nax,
                    .accum_unit = qmmAccumUnit(call.dtype),
                    .dtype = call.dtype,
                    .math_mode = .mlx_stock,
                    .split_k = 1,
                    .bits = call.bits,
                    .group_size = call.group_size,
                    .has_global_scale = call.has_global_scale,
                    .batched = batched,
                    .batch_size = call.b,
                    .grid = .{ root.types.ceilDiv(call.n, 64), root.types.ceilDiv(call.m, nx.bm), call.b },
                    .group_dims = if (nx.staged) .{ 32 * wm, 1, 1 } else .{ 32, wn, wm },
                    .copy_x = false,
                    .kernel_name = KernelName.print("{s}_qmm_t_nax_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_{d}_bm_{d}_bn_64_wm_{d}_wn_{d}", .{
                        call.mode.prefix(),
                        call.dtype.typeString(),
                        call.group_size,
                        call.bits,
                        hgs,
                        @intFromBool(nx.aligned_n),
                        batch_int,
                        nx.bm,
                        wm,
                        wn,
                    }),
                } };
            },
            .qmv_quad => .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .batched = batched,
                .batch_size = call.b,
                .takes_m = false,
                .has_third_input = false,
                .grid = .{ call.m, root.types.ceilDiv(call.n, 64), call.b },
                .group_dims = .{ 32, 1, 1 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmv_quad_{s}_gs_{d}_b_{d}_d_{d}_batch_{d}", .{ call.mode.prefix(), call.dtype.typeString(), call.group_size, call.bits, call.k, batch_int }),
            } },
            .qmv_wide => |w| .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = batched,
                .batch_size = call.b,
                .is_qmv_wide = true,
                .grid = .{ root.types.ceilDiv(call.m, w.vecs_per_tg), root.types.ceilDiv(call.n, 4), call.b },
                .group_dims = .{ 32, 2, 1 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmv_wide_{s}_gs_{d}_b_{d}_hgs_{d}_nv_{d}_kl_16_batch_{d}", .{ call.mode.prefix(), call.dtype.typeString(), call.group_size, call.bits, hgs, w.vecs_per_tg, batch_int }),
            } },
            .qmv_fast => |f| .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = batched,
                .batch_size = call.b,
                .takes_m = false,
                .grid = .{ call.m, root.types.ceilDiv(call.n, 2 * f.results_per_simdgroup), call.b },
                .group_dims = .{ 32, 2, 1 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmv_fast_{s}_gs_{d}_b_{d}_hgs_{d}_batch_{d}_pr_{d}_r_{d}", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                    batch_int,
                    @intFromBool(f.partial_rows),
                    f.results_per_simdgroup,
                }),
            } },
            .qmv => .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = batched,
                .batch_size = call.b,
                .takes_m = false,
                .grid = .{ call.m, root.types.ceilDiv(call.n, 8), call.b },
                .group_dims = .{ 32, 2, 1 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmv_{s}_gs_{d}_b_{d}_hgs_{d}_batch_{d}_pr_0_r_4", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                    batch_int,
                }),
            } },
            .qmv_mma => |mma| .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = false,
                .batch_size = 1,
                .grid = .{ call.n / mma.bn, 1, 1 },
                .group_dims = .{ 32, mma.wk, 1 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmv_mma_{s}_gs_{d}_b_{d}_hgs_{d}_wk_{d}_bn_{d}_tm_{d}", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                    mma.wk,
                    mma.bn,
                    mma.tm,
                }),
            } },
            .qmm_t_splitk => |sk| .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .math_mode = .mlx_stock,
                .split_k = sk.split_k,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = false,
                .batch_size = 1,
                .grid = .{ root.types.ceilDiv(call.n, 32), root.types.ceilDiv(call.m, 32), sk.split_k },
                .group_dims = .{ 32, 2, 2 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmm_t_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_0_bm_32_bn_32", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                    @intFromBool(sk.aligned_n),
                }),
            } },
            .qmm_t => |pl| .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = batched,
                .batch_size = call.b,
                .grid = .{ root.types.ceilDiv(call.n, pl.bn), root.types.ceilDiv(call.m, pl.bm), call.b },
                .group_dims = .{ 32, 2, 2 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmm_t_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_{d}_bm_{d}_bn_{d}", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                    @intFromBool(pl.aligned_n),
                    batch_int,
                    pl.bm,
                    pl.bn,
                }),
            } },
            .qmm_n => .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .transpose = false,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = batched,
                .batch_size = call.b,
                .grid = .{ root.types.ceilDiv(call.n, 32), root.types.ceilDiv(call.m, 32), call.b },
                .group_dims = .{ 32, 2, 2 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qmm_n_{s}_gs_{d}_b_{d}_hgs_{d}_alN_0_batch_{d}_bm_32_bn_32", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                    batch_int,
                }),
            } },
            .qvm => .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .transpose = false,
                .math_mode = .mlx_stock,
                .split_k = 1,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = batched,
                .batch_size = call.b,
                .takes_m = false,
                .grid = .{ call.m, root.types.ceilDiv(call.n, @as(u32, @min(call.group_size, 32)) * 2), call.b },
                .group_dims = .{ 32, 2, 1 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qvm_{s}_gs_{d}_b_{d}_hgs_{d}_batch_{d}", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                    batch_int,
                }),
            } },
            .qvm_splitk => |sk| .{ .stock = .{
                .mode = call.mode,
                .unit = .kg_ops_mlx_all_fp_quantized,
                .accum_unit = qmmAccumUnit(call.dtype),
                .dtype = call.dtype,
                .transpose = false,
                .math_mode = .mlx_stock,
                .split_k = sk.split_k,
                .bits = call.bits,
                .group_size = call.group_size,
                .has_global_scale = call.has_global_scale,
                .batched = batched,
                .batch_size = call.b,
                .takes_m = false,
                .grid = .{ call.m, root.types.ceilDiv(call.n, @as(u32, @min(call.group_size, 32)) * 2), call.b * sk.split_k },
                .group_dims = .{ 32, 2, 1 },
                .copy_x = false,
                .kernel_name = KernelName.print("{s}_qvm_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_spk_{d}", .{
                    call.mode.prefix(),
                    call.dtype.typeString(),
                    call.group_size,
                    call.bits,
                    hgs,
                    sk.split_k,
                }),
            } },
        };
    }

    const use_all_unit = batched or call.bits == 1;
    const affine_qmv_unit: metal_units.UnitId = if (use_all_unit) .kg_ops_mlx_all_quantized else qmvPlainUnit(call.dtype);
    const affine_mm: root.MathMode = if (use_all_unit) .mlx_stock else .mlx_safe;
    const type_string = call.dtype.typeString();
    return .{ .stock = switch (choice) {
        .unsupported => unreachable,
        .qmm_int_nax => |sk| qmmIntNaxPlan(call, sk.split_k),
        .qmv_quad => .{
            .unit = affine_qmv_unit,
            .accum_unit = qmmAccumUnit(call.dtype),
            .dtype = call.dtype,
            .math_mode = affine_mm,
            .split_k = 1,
            .bits = call.bits,
            .group_size = call.group_size,
            .batched = batched,
            .batch_size = call.b,
            .takes_m = false,
            .grid = .{ call.m, root.types.ceilDiv(call.n, 64), call.b },
            .group_dims = .{ 32, 1, 1 },
            .copy_x = false,
            .kernel_name = KernelName.print("affine_qmv_quad_{s}_gs_{d}_b_{d}_d_{d}_batch_{d}", .{ type_string, call.group_size, call.bits, call.k, batch_int }),
        },
        .qmv_wide => |w| .{
            .unit = affine_qmv_unit,
            .accum_unit = qmmAccumUnit(call.dtype),
            .dtype = call.dtype,
            .math_mode = affine_mm,
            .split_k = 1,
            .bits = call.bits,
            .group_size = call.group_size,
            .batched = batched,
            .batch_size = call.b,
            .is_qmv_wide = true,
            .grid = .{ root.types.ceilDiv(call.m, w.vecs_per_tg), root.types.ceilDiv(call.n, 8), call.b },
            .group_dims = .{ 32, 2, 1 },
            .copy_x = false,
            .kernel_name = KernelName.print("affine_qmv_wide_{s}_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_{d}", .{ type_string, call.group_size, call.bits, w.vecs_per_tg, batch_int }),
        },
        .qmv_fast => |f| .{
            .unit = affine_qmv_unit,
            .accum_unit = qmmAccumUnit(call.dtype),
            .dtype = call.dtype,
            .math_mode = affine_mm,
            .split_k = 1,
            .bits = call.bits,
            .group_size = call.group_size,
            .batched = batched,
            .batch_size = call.b,
            .takes_m = false,
            .grid = .{ call.m, root.types.ceilDiv(call.n, 8), call.b },
            .group_dims = .{ 32, 2, 1 },
            .copy_x = false,
            .kernel_name = KernelName.print("affine_qmv_fast_{s}_gs_{d}_b_{d}_hgs_0_batch_{d}_pr_{d}_r_4", .{
                type_string,
                call.group_size,
                call.bits,
                batch_int,
                @intFromBool(f.partial_rows),
            }),
        },
        .qmv => .{
            .unit = affine_qmv_unit,
            .accum_unit = qmmAccumUnit(call.dtype),
            .dtype = call.dtype,
            .math_mode = affine_mm,
            .split_k = 1,
            .bits = call.bits,
            .group_size = call.group_size,
            .batched = batched,
            .batch_size = call.b,
            .takes_m = false,
            .grid = .{ call.m, root.types.ceilDiv(call.n, 8), call.b },
            .group_dims = .{ 32, 2, 1 },
            .copy_x = false,
            .kernel_name = KernelName.print("affine_qmv_{s}_gs_{d}_b_{d}_hgs_0_batch_{d}_pr_0_r_4", .{
                type_string,
                call.group_size,
                call.bits,
                batch_int,
            }),
        },
        .qmv_nax => qmvNaxPlan(call),
        .qmv_mma => |mma| qmvMmaPlan(call, mma.bn, mma.tm),
        .qmm_t_nax_splitk => |sk| qmmNaxPlanFromChoice(call, sk.split_k, sk.staged, sk.bm, true, sk.copy_x),
        .qmm_t_nax => |nx| qmmNaxPlanFromChoice(call, 1, nx.staged, nx.bm, nx.aligned_n, false),
        .qmm_t_splitk => |sk| qmmSplitKPlan(call, sk.split_k, sk.aligned_n),
        .qmm_t => |pl| qmmPlainPlan(call, pl.aligned_n),
        .qmm_n_nax => qmmNNaxPlan(call),
        .qmm_n => qmmNPlainPlan(call),
        .qvm => qvmPlan(call),
        .qvm_splitk => |sk| qvmSplitKPlan(call, sk.split_k),
    } };
}

/// Stock MLX 0.33.0 `QuantizedMatmul::eval_gpu` route: composes `chooseQmm` (pure MLX decision)
/// and `mapQmmChoice` (vendored kernel availability).
pub fn routeQmm(call: QmmCall) QmmRoute {
    const choice = chooseQmm(call);
    var route = mapQmmChoice(call, choice);
    switch (route) {
        .stock => |*plan| plan.max_weight_bytes = maxWeightBytes(choice),
        .unavailable => {},
    }
    return route;
}

/// Most transposed kernels compute the offset of a weight row in `int` (#1666, #1681; `quantized.h:607, 682, 872, 938,
/// 1173`, `quantized_nax.h:965, 1144, 2354`, and the same lines of the fp files). An overflow there is undefined:
/// `qmv_wide` and `qmm_t` read in front of the weight, and `qmv_fast` is right only as the compiler builds it today.
fn maxWeightBytes(choice: MlxQmmChoice) u64 {
    return switch (choice) {
        .qmv_fast, .qmv, .qmv_wide, .qmm_t, .qmm_t_nax, .qmm_t_splitk, .qmm_t_nax_splitk, .qmm_int_nax => 1 << 31,
        // The offset counts words of 4 bytes.
        .qmv_quad => 1 << 33,
        // The offset is an `int64_t`.
        .qmv_nax, .qmv_mma => std.math.maxInt(u64),
        // Without transpose the kernels step through the rows with a pointer.
        .qmm_n_nax, .qmm_n, .qvm, .qvm_splitk, .unsupported => std.math.maxInt(u64),
    };
}

/// `qmv_mma` with the tensor units (`quantized.cpp:728-809`): wk 8, bn 32 (f16/bf16 only).
fn qmvNaxPlan(call: QmmCall) QmmPlan {
    return .{
        .unit = qmmNaxUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .math_mode = .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .grid = .{ call.n / 32, 1, 1 },
        .group_dims = .{ 32, 8, 1 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmv_nax_{s}_gs_{d}_b_{d}_hgs_0_wk_8_bn_32", .{ call.dtype.typeString(), call.group_size, call.bits }),
    };
}

/// `qmv_mma` without the tensor units (`quantized.cpp:728-809`).
fn qmvMmaPlan(call: QmmCall, bn: u32, tm: u32) QmmPlan {
    return .{
        .unit = qmvPlainUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .math_mode = .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .grid = .{ call.n / bn, 1, 1 },
        .group_dims = .{ 32, 4, 1 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmv_mma_{s}_gs_{d}_b_{d}_hgs_0_wk_4_bn_{d}_tm_{d}", .{ call.dtype.typeString(), call.group_size, call.bits, bn, tm }),
    };
}

/// `qmm` (`transpose = true`) without the tensor units (`quantized.cpp:1442-1522`).
fn qmmPlainPlan(call: QmmCall, aligned_n: bool) QmmPlan {
    const batched = call.b > 1;
    const use_all = batched or call.bits == 1;
    return .{
        .unit = if (use_all) .kg_ops_mlx_all_quantized else qmmPlainUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .math_mode = if (use_all) .mlx_stock else .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .batched = batched,
        .batch_size = call.b,
        .grid = .{ root.types.ceilDiv(call.n, 32), root.types.ceilDiv(call.m, 32), call.b },
        .group_dims = .{ 32, 2, 2 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmm_t_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_{d}_bm_32_bn_32", .{ call.dtype.typeString(), call.group_size, call.bits, @intFromBool(aligned_n), @intFromBool(batched) }),
    };
}

/// `qmm_n_nax` (`transpose = false`, `M >= 4`, NAX) (`quantized.cpp:1043-1131`).
fn qmmNNaxPlan(call: QmmCall) QmmPlan {
    const batched = call.b > 1;
    const use_all = batched or call.bits == 1;
    return .{
        .unit = if (use_all) .kg_ops_mlx_all_quantized_nax else qmmNaxUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .transpose = false,
        .math_mode = if (use_all) .mlx_stock else .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .batched = batched,
        .batch_size = call.b,
        .grid = .{ root.types.ceilDiv(call.n, 64), root.types.ceilDiv(call.m, 64), call.b },
        .group_dims = .{ 32, 2, 2 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmm_n_nax_{s}_gs_{d}_b_{d}_hgs_0_alN_0_batch_{d}_bm_64_bn_64_wm_2_wn_2", .{ call.dtype.typeString(), call.group_size, call.bits, @intFromBool(batched) }),
    };
}

/// `qmm_n` (`transpose = false`, `M >= 4`, non-NAX) (`quantized.cpp:1442-1522`).
fn qmmNPlainPlan(call: QmmCall) QmmPlan {
    const batched = call.b > 1;
    const use_all = batched or call.bits == 1;
    return .{
        .unit = if (use_all) .kg_ops_mlx_all_quantized else qmmPlainUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .transpose = false,
        .math_mode = if (use_all) .mlx_stock else .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .batched = batched,
        .batch_size = call.b,
        .grid = .{ root.types.ceilDiv(call.n, 32), root.types.ceilDiv(call.m, 32), call.b },
        .group_dims = .{ 32, 2, 2 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmm_n_{s}_gs_{d}_b_{d}_hgs_0_alN_0_batch_{d}_bm_32_bn_32", .{ call.dtype.typeString(), call.group_size, call.bits, @intFromBool(batched) }),
    };
}

/// `qvm` (`transpose = false`, `M < 4`, `K < 1024`) (`quantized.cpp:948-1019`).
fn qvmPlan(call: QmmCall) QmmPlan {
    const batched = call.b > 1;
    const use_all = batched or call.bits == 1;
    const bn: u32 = @as(u32, @min(call.group_size, 32)) * 2;
    return .{
        .unit = if (use_all) .kg_ops_mlx_all_quantized else qmmPlainUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .transpose = false,
        .math_mode = if (use_all) .mlx_stock else .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .batched = batched,
        .batch_size = call.b,
        .takes_m = false,
        .grid = .{ call.m, root.types.ceilDiv(call.n, bn), call.b },
        .group_dims = .{ 32, 2, 1 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qvm_{s}_gs_{d}_b_{d}_hgs_0_batch_{d}", .{ call.dtype.typeString(), call.group_size, call.bits, @intFromBool(batched) }),
    };
}

/// `qvm_splitk` (`transpose = false`, `M < 4`, `K >= 1024`) (`quantized.cpp:811-946`).
fn qvmSplitKPlan(call: QmmCall, split_k: u32) QmmPlan {
    const batched = call.b > 1;
    const use_all = batched or call.bits == 1;
    const bn: u32 = @as(u32, @min(call.group_size, 32)) * 2;
    return .{
        .unit = if (use_all) .kg_ops_mlx_all_quantized else qmmPlainUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .transpose = false,
        .math_mode = if (use_all) .mlx_stock else .mlx_safe,
        .split_k = split_k,
        .bits = call.bits,
        .group_size = call.group_size,
        .batched = batched,
        .batch_size = call.b,
        .takes_m = false,
        .grid = .{ call.m, root.types.ceilDiv(call.n, bn), call.b * split_k },
        .group_dims = .{ 32, 2, 1 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qvm_splitk_{s}_gs_{d}_b_{d}_hgs_0_spk_{d}", .{ call.dtype.typeString(), call.group_size, call.bits, split_k }),
    };
}

/// Kernel plan of opt-in `qmm_int_nax` (`quantized.cpp:1214-1291`, `#1501`).
fn qmmIntNaxPlan(call: QmmCall, split_k: u32) QmmPlan {
    return .{
        .unit = .kg_ops_mlx_all_quantized_nax,
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .math_mode = .mlx_stock,
        .split_k = split_k,
        .bits = call.bits,
        .group_size = call.group_size,
        .is_int_nax = true,
        .grid = .{ call.n / 64, root.types.ceilDiv(call.m, 64), split_k },
        .group_dims = .{ 128, 1, 1 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmm_t_int_nax{s}_{s}_gs_{d}_b_{d}", .{
            if (split_k > 1) "_splitk" else "",
            call.dtype.typeString(),
            call.group_size,
            call.bits,
        }),
    };
}

/// Kernel plan of `qmm_nax` (`quantized.cpp:1043-1098`) and `qmm_splitk_nax` (`:1594-1610, 1635-1652`).
fn qmmNaxPlanFromChoice(call: QmmCall, split_k: u32, staged: bool, bm: u32, aligned_n: bool, copy_x: bool) QmmPlan {
    const batched = split_k == 1 and call.b > 1;
    const use_all = batched or call.bits == 1;
    const wm: u32 = if (staged) 4 else 2;
    const wn: u32 = if (staged) 1 else 2;
    return .{
        .unit = if (use_all) .kg_ops_mlx_all_quantized_nax else qmmNaxUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .math_mode = if (use_all) .mlx_stock else .mlx_safe,
        .split_k = split_k,
        .bits = call.bits,
        .group_size = call.group_size,
        .batched = batched,
        .batch_size = if (batched) call.b else 1,
        .grid = .{ root.types.ceilDiv(call.n, 64), root.types.ceilDiv(call.m, bm), if (batched) call.b else split_k },
        .group_dims = if (staged) .{ 32 * wm, 1, 1 } else .{ 32, wn, wm },
        .copy_x = copy_x,
        .kernel_name = KernelName.print("affine_qmm_t_nax{s}_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_{d}_bm_{d}_bn_64_wm_{d}_wn_{d}", .{
            if (split_k > 1) "_splitk" else "",
            call.dtype.typeString(),
            call.group_size,
            call.bits,
            @intFromBool(aligned_n),
            @intFromBool(batched),
            bm,
            wm,
            wn,
        }),
    };
}

/// Kernel plan of `qmm_splitk` without the tensor units (`quantized.cpp:1800-1826`).
fn qmmSplitKPlan(call: QmmCall, split_k: u32, aligned_n: bool) QmmPlan {
    const use_all = call.bits == 1;
    return .{
        .unit = if (use_all) .kg_ops_mlx_all_quantized else qmmPlainUnit(call.dtype),
        .accum_unit = qmmAccumUnit(call.dtype),
        .dtype = call.dtype,
        .math_mode = if (use_all) .mlx_stock else .mlx_safe,
        .split_k = split_k,
        .bits = call.bits,
        .group_size = call.group_size,
        .grid = .{ root.types.ceilDiv(call.n, 32), root.types.ceilDiv(call.m, 32), split_k },
        .group_dims = .{ 32, 2, 2 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmm_t_splitk_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32", .{
            call.dtype.typeString(),
            call.group_size,
            call.bits,
            @intFromBool(aligned_n),
        }),
    };
}

const QmmArg = enum { w, scales, biases, x, y };
const QmmBf16NaxKernel = enum { nax_bf16 };
const QmmBf16PlainKernel = enum { qmm_bf16 };
const QmvBf16Kernel = enum { qmv_bf16 };
const QmvWideBf16Kernel = enum { qmv_wide_bf16 };
const QmmF32NaxKernel = enum { nax_f32 };
const QmmF32PlainKernel = enum { qmm_f32 };
const QmvF32Kernel = enum { qmv_f32 };
const QmvWideF32Kernel = enum { qmv_wide_f32 };
const QmmF16NaxKernel = enum { nax_f16 };
const QmmF16PlainKernel = enum { qmm_f16 };
const QmvF16Kernel = enum { qmv_f16 };
const QmvWideF16Kernel = enum { qmv_wide_f16 };
const QmmFpRoute = enum { f32, f16, bf16 };
const QmmFpNaxRoute = enum { f32, f16, bf16 };
const QmmAllAffineRoute = enum { t, n, qmv0, qmv1, wide0, wide1 };
const QmmAllAffineNaxRoute = enum { f32_0, f32_1, f16_0, f16_1, bf16_0, bf16_1 };
const QmmDims = struct {
    mode: QuantMode = .affine,
    b: u32 = 1,
    m: u32,
    n: u32,
    k: u32,
    split_k: u32,
    bits: u32,
    group_size: u32,
    dtype: FloatDType,
    transpose: bool,
    has_global_scale: bool = false,
};

const F32_GROUP_SIZES = [_]u32{ 32, 64, 128 };
const F32_BITS = [_]u32{ 2, 3, 4, 5, 6, 8 };

const QMM_NAX_BF16_KERNELS: [141][:0]const u8 = blk: {
    @setEvalBranchQuota(120_000);
    var out: [141][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_]u32{ 32, 64 }) |bm| {
                for ([_]u32{ 0, 1 }) |al| {
                    out[i] = std.fmt.comptimePrint(
                        "affine_qmm_t_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_{d}_bn_64_wm_2_wn_2",
                        .{ gs, b, al, bm },
                    );
                    i += 1;
                }
            }
            out[i] = std.fmt.comptimePrint(
                "affine_qmm_t_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
                .{ gs, b },
            );
            out[i + 1] = std.fmt.comptimePrint(
                "affine_qmm_t_nax_splitk_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
                .{ gs, b },
            );
            out[i + 2] = std.fmt.comptimePrint(
                "affine_qmm_n_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2",
                .{ gs, b },
            );
            i += 3;
        }
        for ([_]u32{ 3, 4, 5, 6, 8 }) |b| {
            out[i] = std.fmt.comptimePrint(
                "affine_qmv_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_wk_8_bn_32",
                .{ gs, b },
            );
            i += 1;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMM_BF16_KERNELS: [144][:0]const u8 = blk: {
    @setEvalBranchQuota(100_000);
    var out: [144][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_]u32{ 0, 1 }) |al| {
                out[i] = std.fmt.comptimePrint(
                    "affine_qmm_t_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32",
                    .{ gs, b, al },
                );
                out[i + 1] = std.fmt.comptimePrint(
                    "affine_qmm_t_splitk_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32",
                    .{ gs, b, al },
                );
                i += 2;
            }
            out[i] = std.fmt.comptimePrint(
                "affine_qmm_n_bfloat16_t_gs_{d}_b_{d}_hgs_0_alN_0_batch_0_bm_32_bn_32",
                .{ gs, b },
            );
            out[i + 1] = std.fmt.comptimePrint(
                "affine_qvm_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0",
                .{ gs, b },
            );
            out[i + 2] = std.fmt.comptimePrint(
                "affine_qvm_splitk_bfloat16_t_gs_{d}_b_{d}_hgs_0_spk_8",
                .{ gs, b },
            );
            out[i + 3] = std.fmt.comptimePrint(
                "affine_qvm_splitk_bfloat16_t_gs_{d}_b_{d}_hgs_0_spk_32",
                .{ gs, b },
            );
            i += 4;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMV_BF16_KERNELS: [123][:0]const u8 = blk: {
    @setEvalBranchQuota(120_000);
    var out: [123][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_][]const u8{ "16_tm_1", "16_tm_2", "32_tm_1" }) |bn_tm| {
                out[i] = std.fmt.comptimePrint("affine_qmv_mma_bfloat16_t_gs_{d}_b_{d}_hgs_0_wk_4_bn_{s}", .{ gs, b, bn_tm });
                i += 1;
            }
            out[i] = std.fmt.comptimePrint("affine_qmv_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_0_r_4", .{ gs, b });
            i += 1;
            for ([_]u32{ 0, 1 }) |pr| {
                out[i] = std.fmt.comptimePrint("affine_qmv_fast_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_{d}_r_4", .{ gs, b, pr });
                i += 1;
            }
        }
    }
    for ([_][2]u32{ .{ 32, 64 }, .{ 32, 128 }, .{ 64, 64 }, .{ 64, 128 }, .{ 128, 128 } }) |gd| {
        for ([_]u32{ 2, 4, 8 }) |b| {
            out[i] = std.fmt.comptimePrint("affine_qmv_quad_bfloat16_t_gs_{d}_b_{d}_d_{d}_batch_0", .{ gd[0], b, gd[1] });
            i += 1;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMV_WIDE_BF16_KERNELS: [126][:0]const u8 = blk: {
    @setEvalBranchQuota(120_000);
    var out: [126][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for (2..9) |nv| {
                out[i] = std.fmt.comptimePrint("affine_qmv_wide_bfloat16_t_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_0", .{ gs, b, nv });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMM_NAX_F32_KERNELS: [126][:0]const u8 = blk: {
    @setEvalBranchQuota(100_000);
    var out: [126][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_]u32{ 32, 64 }) |bm| {
                for ([_]u32{ 0, 1 }) |al| {
                    out[i] = std.fmt.comptimePrint(
                        "affine_qmm_t_nax_float_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_{d}_bn_64_wm_2_wn_2",
                        .{ gs, b, al, bm },
                    );
                    i += 1;
                }
                out[i] = std.fmt.comptimePrint(
                    "affine_qmm_t_nax_splitk_float_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_{d}_bn_64_wm_2_wn_2",
                    .{ gs, b, bm },
                );
                i += 1;
            }
            out[i] = std.fmt.comptimePrint(
                "affine_qmm_n_nax_float_gs_{d}_b_{d}_hgs_0_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2",
                .{ gs, b },
            );
            i += 1;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMM_F32_KERNELS: [144][:0]const u8 = blk: {
    @setEvalBranchQuota(100_000);
    var out: [144][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_]u32{ 0, 1 }) |al| {
                out[i] = std.fmt.comptimePrint(
                    "affine_qmm_t_float_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32",
                    .{ gs, b, al },
                );
                out[i + 1] = std.fmt.comptimePrint(
                    "affine_qmm_t_splitk_float_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32",
                    .{ gs, b, al },
                );
                i += 2;
            }
            out[i] = std.fmt.comptimePrint(
                "affine_qmm_n_float_gs_{d}_b_{d}_hgs_0_alN_0_batch_0_bm_32_bn_32",
                .{ gs, b },
            );
            out[i + 1] = std.fmt.comptimePrint(
                "affine_qvm_float_gs_{d}_b_{d}_hgs_0_batch_0",
                .{ gs, b },
            );
            out[i + 2] = std.fmt.comptimePrint(
                "affine_qvm_splitk_float_gs_{d}_b_{d}_hgs_0_spk_8",
                .{ gs, b },
            );
            out[i + 3] = std.fmt.comptimePrint(
                "affine_qvm_splitk_float_gs_{d}_b_{d}_hgs_0_spk_32",
                .{ gs, b },
            );
            i += 4;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMV_F32_KERNELS: [123][:0]const u8 = blk: {
    @setEvalBranchQuota(120_000);
    var out: [123][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_][]const u8{ "16_tm_1", "16_tm_2", "32_tm_1" }) |bn_tm| {
                out[i] = std.fmt.comptimePrint("affine_qmv_mma_float_gs_{d}_b_{d}_hgs_0_wk_4_bn_{s}", .{ gs, b, bn_tm });
                i += 1;
            }
            out[i] = std.fmt.comptimePrint("affine_qmv_float_gs_{d}_b_{d}_hgs_0_batch_0_pr_0_r_4", .{ gs, b });
            i += 1;
            for ([_]u32{ 0, 1 }) |pr| {
                out[i] = std.fmt.comptimePrint("affine_qmv_fast_float_gs_{d}_b_{d}_hgs_0_batch_0_pr_{d}_r_4", .{ gs, b, pr });
                i += 1;
            }
        }
    }
    for ([_][2]u32{ .{ 32, 64 }, .{ 32, 128 }, .{ 64, 64 }, .{ 64, 128 }, .{ 128, 128 } }) |gd| {
        for ([_]u32{ 2, 4, 8 }) |b| {
            out[i] = std.fmt.comptimePrint("affine_qmv_quad_float_gs_{d}_b_{d}_d_{d}_batch_0", .{ gd[0], b, gd[1] });
            i += 1;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMV_WIDE_F32_KERNELS: [126][:0]const u8 = blk: {
    @setEvalBranchQuota(120_000);
    var out: [126][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for (2..9) |nv| {
                out[i] = std.fmt.comptimePrint("affine_qmv_wide_float_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_0", .{ gs, b, nv });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMM_NAX_F16_KERNELS: [141][:0]const u8 = blk: {
    @setEvalBranchQuota(120_000);
    var out: [141][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_]u32{ 32, 64 }) |bm| {
                for ([_]u32{ 0, 1 }) |al| {
                    out[i] = std.fmt.comptimePrint(
                        "affine_qmm_t_nax_float16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_{d}_bn_64_wm_2_wn_2",
                        .{ gs, b, al, bm },
                    );
                    i += 1;
                }
            }
            out[i] = std.fmt.comptimePrint(
                "affine_qmm_t_nax_float16_t_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
                .{ gs, b },
            );
            out[i + 1] = std.fmt.comptimePrint(
                "affine_qmm_t_nax_splitk_float16_t_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
                .{ gs, b },
            );
            out[i + 2] = std.fmt.comptimePrint(
                "affine_qmm_n_nax_float16_t_gs_{d}_b_{d}_hgs_0_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2",
                .{ gs, b },
            );
            i += 3;
        }
        for ([_]u32{ 3, 4, 5, 6, 8 }) |b| {
            out[i] = std.fmt.comptimePrint(
                "affine_qmv_nax_float16_t_gs_{d}_b_{d}_hgs_0_wk_8_bn_32",
                .{ gs, b },
            );
            i += 1;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMM_F16_KERNELS: [144][:0]const u8 = blk: {
    @setEvalBranchQuota(100_000);
    var out: [144][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_]u32{ 0, 1 }) |al| {
                out[i] = std.fmt.comptimePrint(
                    "affine_qmm_t_float16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32",
                    .{ gs, b, al },
                );
                out[i + 1] = std.fmt.comptimePrint(
                    "affine_qmm_t_splitk_float16_t_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32",
                    .{ gs, b, al },
                );
                i += 2;
            }
            out[i] = std.fmt.comptimePrint(
                "affine_qmm_n_float16_t_gs_{d}_b_{d}_hgs_0_alN_0_batch_0_bm_32_bn_32",
                .{ gs, b },
            );
            out[i + 1] = std.fmt.comptimePrint(
                "affine_qvm_float16_t_gs_{d}_b_{d}_hgs_0_batch_0",
                .{ gs, b },
            );
            out[i + 2] = std.fmt.comptimePrint(
                "affine_qvm_splitk_float16_t_gs_{d}_b_{d}_hgs_0_spk_8",
                .{ gs, b },
            );
            out[i + 3] = std.fmt.comptimePrint(
                "affine_qvm_splitk_float16_t_gs_{d}_b_{d}_hgs_0_spk_32",
                .{ gs, b },
            );
            i += 4;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMV_F16_KERNELS: [123][:0]const u8 = blk: {
    @setEvalBranchQuota(120_000);
    var out: [123][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for ([_][]const u8{ "16_tm_1", "16_tm_2", "32_tm_1" }) |bn_tm| {
                out[i] = std.fmt.comptimePrint("affine_qmv_mma_float16_t_gs_{d}_b_{d}_hgs_0_wk_4_bn_{s}", .{ gs, b, bn_tm });
                i += 1;
            }
            out[i] = std.fmt.comptimePrint("affine_qmv_float16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_0_r_4", .{ gs, b });
            i += 1;
            for ([_]u32{ 0, 1 }) |pr| {
                out[i] = std.fmt.comptimePrint("affine_qmv_fast_float16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_{d}_r_4", .{ gs, b, pr });
                i += 1;
            }
        }
    }
    for ([_][2]u32{ .{ 32, 64 }, .{ 32, 128 }, .{ 64, 64 }, .{ 64, 128 }, .{ 128, 128 } }) |gd| {
        for ([_]u32{ 2, 4, 8 }) |b| {
            out[i] = std.fmt.comptimePrint("affine_qmv_quad_float16_t_gs_{d}_b_{d}_d_{d}_batch_0", .{ gd[0], b, gd[1] });
            i += 1;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const QMV_WIDE_F16_KERNELS: [126][:0]const u8 = blk: {
    @setEvalBranchQuota(120_000);
    var out: [126][:0]const u8 = undefined;
    var i: usize = 0;
    for (F32_GROUP_SIZES) |gs| {
        for (F32_BITS) |b| {
            for (2..9) |nv| {
                out[i] = std.fmt.comptimePrint("affine_qmv_wide_float16_t_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_0", .{ gs, b, nv });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const FP_MODES = [_]struct { name: []const u8, gs: u32, bits: u32, hgs: u32, has_quad: bool }{
    .{ .name = "mxfp8", .gs = 32, .bits = 8, .hgs = 0, .has_quad = true },
    .{ .name = "mxfp4", .gs = 32, .bits = 4, .hgs = 0, .has_quad = true },
    .{ .name = "nvfp4", .gs = 16, .bits = 4, .hgs = 0, .has_quad = true },
    .{ .name = "nvfp4", .gs = 16, .bits = 4, .hgs = 1, .has_quad = false },
};
const ALL_AFFINE_BITS = [_]u32{ 1, 2, 3, 4, 5, 6, 8 };

fn comptimeFpQmmKernels(comptime dt: FloatDType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        const ts = dt.typeString();
        const extra_64x64: usize = switch (dt) {
            .float32 => 0,
            .bfloat16 => 8,
            .float16 => 12,
        };
        const total = 140 + extra_64x64;
        var out: [total][:0]const u8 = undefined;
        var i: usize = 0;
        for (FP_MODES) |fm| {
            for ([_]u32{ 0, 1 }) |al| {
                for ([_]u32{ 0, 1 }) |bat| {
                    out[i] = std.fmt.comptimePrint("{s}_qmm_t_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_{d}_bm_32_bn_32", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, al, bat });
                    i += 1;
                }
                out[i] = std.fmt.comptimePrint("{s}_qmm_t_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_0_bm_32_bn_32", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, al });
                i += 1;
            }
            for ([_]u32{ 0, 1 }) |bat| {
                out[i] = std.fmt.comptimePrint("{s}_qmm_n_{s}_gs_{d}_b_{d}_hgs_{d}_alN_0_batch_{d}_bm_32_bn_32", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, bat });
                out[i + 1] = std.fmt.comptimePrint("{s}_qvm_{s}_gs_{d}_b_{d}_hgs_{d}_batch_{d}", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, bat });
                out[i + 2] = std.fmt.comptimePrint("{s}_qmv_{s}_gs_{d}_b_{d}_hgs_{d}_batch_{d}_pr_0_r_4", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, bat });
                out[i + 3] = std.fmt.comptimePrint("{s}_qmv_fast_{s}_gs_{d}_b_{d}_hgs_{d}_batch_{d}_pr_0_r_4", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, bat });
                out[i + 4] = std.fmt.comptimePrint("{s}_qmv_fast_{s}_gs_{d}_b_{d}_hgs_{d}_batch_{d}_pr_1_r_4", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, bat });
                i += 5;
                for (2..6) |nv| {
                    out[i] = std.fmt.comptimePrint("{s}_qmv_wide_{s}_gs_{d}_b_{d}_hgs_{d}_nv_{d}_kl_16_batch_{d}", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, nv, bat });
                    i += 1;
                }
                if (fm.has_quad) {
                    for ([_]u32{ 64, 128 }) |d| {
                        out[i] = std.fmt.comptimePrint("{s}_qmv_quad_{s}_gs_{d}_b_{d}_d_{d}_batch_{d}", .{ fm.name, ts, fm.gs, fm.bits, d, bat });
                        i += 1;
                    }
                }
            }
            out[i] = std.fmt.comptimePrint("{s}_qvm_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_spk_8", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs });
            out[i + 1] = std.fmt.comptimePrint("{s}_qvm_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_spk_32", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs });
            i += 2;
            for ([_]u32{ 4, 8 }) |wk| {
                for ([_]u32{ 1, 2 }) |tm| {
                    out[i] = std.fmt.comptimePrint("{s}_qmv_mma_{s}_gs_{d}_b_{d}_hgs_{d}_wk_{d}_bn_16_tm_{d}", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, wk, tm });
                    i += 1;
                }
            }
        }
        for ([_]u32{ 0, 1 }) |hgs| {
            for ([_]u32{ 0, 1 }) |pr| {
                for ([_]u32{ 0, 1 }) |bat| {
                    out[i] = std.fmt.comptimePrint("nvfp4_qmv_fast_{s}_gs_16_b_4_hgs_{d}_batch_{d}_pr_{d}_r_2", .{ ts, hgs, bat, pr });
                    i += 1;
                }
            }
        }
        if (dt == .float16) {
            for ([_]u32{ 0, 1 }) |al| {
                for ([_]u32{ 0, 1 }) |bat| {
                    out[i] = std.fmt.comptimePrint("mxfp4_qmm_t_float16_t_gs_32_b_4_hgs_0_alN_{d}_batch_{d}_bm_64_bn_64", .{ al, bat });
                    out[i + 1] = std.fmt.comptimePrint("nvfp4_qmm_t_float16_t_gs_16_b_4_hgs_0_alN_{d}_batch_{d}_bm_64_bn_64", .{ al, bat });
                    out[i + 2] = std.fmt.comptimePrint("nvfp4_qmm_t_float16_t_gs_16_b_4_hgs_1_alN_{d}_batch_{d}_bm_64_bn_64", .{ al, bat });
                    i += 3;
                }
            }
        } else if (dt == .bfloat16) {
            for ([_]u32{ 0, 1 }) |hgs| {
                for ([_]u32{ 0, 1 }) |al| {
                    for ([_]u32{ 0, 1 }) |bat| {
                        out[i] = std.fmt.comptimePrint("nvfp4_qmm_t_bfloat16_t_gs_16_b_4_hgs_{d}_alN_{d}_batch_{d}_bm_64_bn_64", .{ hgs, al, bat });
                        i += 1;
                    }
                }
            }
        }
        std.debug.assert(i == out.len);
        const final = out;
        return &final;
    }
}

fn comptimeFpQmmNaxKernels(comptime dt: FloatDType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(500_000);
        const ts = dt.typeString();
        const extra_staged: usize = if (dt == .float32) 0 else 12;
        var out: [44 + extra_staged][:0]const u8 = undefined;
        var i: usize = 0;
        for (FP_MODES) |fm| {
            for ([_]u32{ 32, 64 }) |bm| {
                for ([_]u32{ 0, 1 }) |al| {
                    for ([_]u32{ 0, 1 }) |bat| {
                        out[i] = std.fmt.comptimePrint("{s}_qmm_t_nax_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_{d}_bm_{d}_bn_64_wm_2_wn_2", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, al, bat, bm });
                        i += 1;
                    }
                }
                out[i] = std.fmt.comptimePrint("{s}_qmm_t_nax_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_alN_1_batch_0_bm_{d}_bn_64_wm_2_wn_2", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs, bm });
                i += 1;
            }
            out[i] = std.fmt.comptimePrint("{s}_qmv_nax_{s}_gs_{d}_b_{d}_hgs_{d}_wk_8_bn_32", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs });
            i += 1;
            if (dt != .float32) {
                out[i] = std.fmt.comptimePrint("{s}_qmm_t_nax_{s}_gs_{d}_b_{d}_hgs_{d}_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs });
                out[i + 1] = std.fmt.comptimePrint("{s}_qmm_t_nax_{s}_gs_{d}_b_{d}_hgs_{d}_alN_1_batch_1_bm_64_bn_64_wm_4_wn_1", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs });
                out[i + 2] = std.fmt.comptimePrint("{s}_qmm_t_nax_splitk_{s}_gs_{d}_b_{d}_hgs_{d}_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .{ fm.name, ts, fm.gs, fm.bits, fm.hgs });
                i += 3;
            }
        }
        std.debug.assert(i == out.len);
        const final = out;
        return &final;
    }
}

fn comptimeAllAffineQmmTKernels(comptime dt: FloatDType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(500_000);
        const ts = dt.typeString();
        var out: [126][:0]const u8 = undefined;
        var i: usize = 0;
        for (F32_GROUP_SIZES) |gs| {
            for (ALL_AFFINE_BITS) |b| {
                for ([_]u32{ 0, 1 }) |al| {
                    for ([_]u32{ 0, 1 }) |bat| {
                        out[i] = std.fmt.comptimePrint("affine_qmm_t_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_{d}_bm_32_bn_32", .{ ts, gs, b, al, bat });
                        i += 1;
                    }
                    out[i] = std.fmt.comptimePrint("affine_qmm_t_splitk_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32", .{ ts, gs, b, al });
                    i += 1;
                }
            }
        }
        std.debug.assert(i == out.len);
        const final = out;
        return &final;
    }
}

fn comptimeAllAffineQmmNKernels(comptime dt: FloatDType) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(500_000);
        const ts = dt.typeString();
        var out: [126][:0]const u8 = undefined;
        var i: usize = 0;
        for (F32_GROUP_SIZES) |gs| {
            for (ALL_AFFINE_BITS) |b| {
                for ([_]u32{ 0, 1 }) |bat| {
                    out[i] = std.fmt.comptimePrint("affine_qmm_n_{s}_gs_{d}_b_{d}_hgs_0_alN_0_batch_{d}_bm_32_bn_32", .{ ts, gs, b, bat });
                    out[i + 1] = std.fmt.comptimePrint("affine_qvm_{s}_gs_{d}_b_{d}_hgs_0_batch_{d}", .{ ts, gs, b, bat });
                    i += 2;
                }
                out[i] = std.fmt.comptimePrint("affine_qvm_splitk_{s}_gs_{d}_b_{d}_hgs_0_spk_8", .{ ts, gs, b });
                out[i + 1] = std.fmt.comptimePrint("affine_qvm_splitk_{s}_gs_{d}_b_{d}_hgs_0_spk_32", .{ ts, gs, b });
                i += 2;
            }
        }
        std.debug.assert(i == out.len);
        const final = out;
        return &final;
    }
}

fn comptimeAllAffineQmvKernels(comptime dt: FloatDType, comptime bat: u32) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(500_000);
        const ts = dt.typeString();
        var out: [81][:0]const u8 = undefined;
        var i: usize = 0;
        for (F32_GROUP_SIZES) |gs| {
            for (ALL_AFFINE_BITS) |b| {
                out[i] = std.fmt.comptimePrint("affine_qmv_{s}_gs_{d}_b_{d}_hgs_0_batch_{d}_pr_0_r_4", .{ ts, gs, b, bat });
                out[i + 1] = std.fmt.comptimePrint("affine_qmv_fast_{s}_gs_{d}_b_{d}_hgs_0_batch_{d}_pr_0_r_4", .{ ts, gs, b, bat });
                out[i + 2] = std.fmt.comptimePrint("affine_qmv_fast_{s}_gs_{d}_b_{d}_hgs_0_batch_{d}_pr_1_r_4", .{ ts, gs, b, bat });
                i += 3;
            }
        }
        for ([_][2]u32{ .{ 32, 64 }, .{ 32, 128 }, .{ 64, 64 }, .{ 64, 128 }, .{ 128, 128 } }) |gd| {
            for ([_]u32{ 2, 4, 8 }) |b| {
                out[i] = std.fmt.comptimePrint("affine_qmv_quad_{s}_gs_{d}_b_{d}_d_{d}_batch_{d}", .{ ts, gd[0], b, gd[1], bat });
                i += 1;
            }
        }
        for ([_]u32{ 32, 64, 128 }) |gs| {
            out[i] = std.fmt.comptimePrint("affine_qmv_quad_{s}_gs_{d}_b_1_d_128_batch_{d}", .{ ts, gs, bat });
            i += 1;
        }
        std.debug.assert(i == out.len);
        const final = out;
        return &final;
    }
}

fn comptimeAllAffineQmvWideKernels(comptime dt: FloatDType, comptime bat: u32) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(500_000);
        const ts = dt.typeString();
        var out: [147][:0]const u8 = undefined;
        var i: usize = 0;
        for (F32_GROUP_SIZES) |gs| {
            for (ALL_AFFINE_BITS) |b| {
                for (2..9) |nv| {
                    out[i] = std.fmt.comptimePrint("affine_qmv_wide_{s}_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_{d}", .{ ts, gs, b, nv, bat });
                    i += 1;
                }
            }
        }
        std.debug.assert(i == out.len);
        const final = out;
        return &final;
    }
}

fn comptimeAllAffineNaxKernels(comptime dt: FloatDType, comptime bat: u32) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(500_000);
        const ts = dt.typeString();
        const extra: usize = if (bat == 0) 42 else if (dt == .float32) 0 else 21;
        var out: [105 + extra][:0]const u8 = undefined;
        var i: usize = 0;
        for (F32_GROUP_SIZES) |gs| {
            for (ALL_AFFINE_BITS) |b| {
                for ([_]u32{ 32, 64 }) |bm| {
                    for ([_]u32{ 0, 1 }) |al| {
                        out[i] = std.fmt.comptimePrint("affine_qmm_t_nax_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_{d}_bm_{d}_bn_64_wm_2_wn_2", .{ ts, gs, b, al, bat, bm });
                        i += 1;
                    }
                }
                out[i] = std.fmt.comptimePrint("affine_qmm_n_nax_{s}_gs_{d}_b_{d}_hgs_0_alN_0_batch_{d}_bm_64_bn_64_wm_2_wn_2", .{ ts, gs, b, bat });
                i += 1;
                if (bat == 0) {
                    if (dt == .float32) {
                        out[i] = std.fmt.comptimePrint("affine_qmm_t_nax_splitk_float_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_32_bn_64_wm_2_wn_2", .{ gs, b });
                        out[i + 1] = std.fmt.comptimePrint("affine_qmm_t_nax_splitk_float_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2", .{ gs, b });
                        i += 2;
                    } else {
                        out[i] = std.fmt.comptimePrint("affine_qmm_t_nax_{s}_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .{ ts, gs, b });
                        out[i + 1] = std.fmt.comptimePrint("affine_qmm_t_nax_splitk_{s}_gs_{d}_b_{d}_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .{ ts, gs, b });
                        i += 2;
                    }
                } else if (dt != .float32) {
                    out[i] = std.fmt.comptimePrint("affine_qmm_t_nax_{s}_gs_{d}_b_{d}_hgs_0_alN_1_batch_1_bm_64_bn_64_wm_4_wn_1", .{ ts, gs, b });
                    i += 1;
                }
            }
        }
        std.debug.assert(i == out.len);
        const final = out;
        return &final;
    }
}

fn qmmDims(facts: *const op_contract.Facts(QmmArg), d: QmmDims) op_contract.Error!op_contract.Need(QmmArg, QmmDims) {
    if (d.b == 0 or d.m == 0 or d.n == 0 or d.k == 0 or d.split_k == 0) return error.InvalidShape;
    // Transposed split-K partitions K evenly; non-transposed qvm_splitk handles a ragged final block.
    if (d.transpose and d.k % d.split_k != 0) return error.InvalidShape;
    const expected_dt = d.dtype.toDType();
    const expected_sc_dt: ext.DType = if (d.mode.isFp()) .uint8 else expected_dt;
    const expected_b_dt: ext.DType = if (d.has_global_scale) .float32 else expected_sc_dt;
    if (facts.get(.x).?.dtype != expected_dt or
        facts.get(.scales).?.dtype != expected_sc_dt or
        facts.get(.biases).?.dtype != expected_b_dt)
    {
        return error.InvalidDType;
    }
    // Transposed split-K kernels write float32 partial sums; non-transposed qvm_splitk and
    // non-split-K kernels write the output dtype (`quantized.cpp:873, 1625, 1785`).
    const expected_y_dt: ext.DType = if (d.transpose and d.split_k > 1) .float32 else expected_dt;
    if (facts.get(.y).?.dtype != expected_y_dt) return error.InvalidDType;
    const w_rows: u32 = if (d.transpose) d.n else d.k;
    const q_axis: u32 = if (d.transpose) d.k else d.n;
    if (q_axis % d.group_size != 0) return error.InvalidShape;
    const groups = try op_contract.checkedMulU64(w_rows, q_axis / d.group_size);
    const w_mat = try op_contract.checkedMulU64(w_rows, @as(u64, q_axis) * d.bits / 32);
    const x_mat = try op_contract.checkedMulU64(d.m, d.k);
    const y_mat = try op_contract.checkedMulU64(try op_contract.checkedMulU64(d.m, d.n), d.split_k);
    // Broadcast batch dimensions can legitimately share a single matrix (`stride == 0`), so
    // require at least one matrix on batched strided inputs and full `b * y_mat` on contiguous `y`.
    const in_b: u64 = if (d.b > 1) 1 else d.b;
    return .{ .dims = d, .elems = .init(.{
        .w = try op_contract.checkedMulU64(w_mat, in_b),
        .scales = try op_contract.checkedMulU64(groups, in_b),
        .biases = if (d.has_global_scale) 1 else try op_contract.checkedMulU64(groups, in_b),
        .x = try op_contract.checkedMulU64(x_mat, in_b),
        .y = try op_contract.checkedMulU64(y_mat, d.b),
    }) };
}

fn checkLast2RowContig(f: op_contract.ArgFacts) op_contract.Error!void {
    if (f.ndim < 2) return;
    const last_dim = f.shape[f.ndim - 1];
    if (last_dim > 1 and f.strides[f.ndim - 1] != 1) return error.InvalidShape;
    if (f.shape[f.ndim - 2] > 1 and f.strides[f.ndim - 2] != @as(i64, last_dim)) return error.InvalidShape;
}

fn qmmBatchedDims(facts: *const op_contract.Facts(QmmArg), d: QmmDims) op_contract.Error!op_contract.Need(QmmArg, QmmDims) {
    try checkLast2RowContig(facts.get(.w).?);
    try checkLast2RowContig(facts.get(.scales).?);
    try checkLast2RowContig(facts.get(.biases).?);
    try checkLast2RowContig(facts.get(.x).?);
    return qmmDims(facts, d);
}

fn stockArg(comptime Kernel: type, role: op_contract.OperandRole, dtypes: op_contract.DTypeSet) op_contract.ArgContract(Kernel) {
    return .{
        .role = role,
        .required = true,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        // Inputs may carry extra leading batch slices when x.ndim <= 2 and w.ndim > 2 (ops.cpp:5097).
        .extent = if (role == .buffer_wo) .exact else .at_least,
        .in_place_with = null,
    };
}

fn stockBatchedInputArg(comptime Kernel: type, dtypes: op_contract.DTypeSet) op_contract.ArgContract(Kernel) {
    return .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.strided),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn qmmBf16Contract(comptime K: type, comptime kernels: []const [:0]const u8) op_contract.OpContract(QmmArg, K, QmmDims, QmmDims) {
    return .{
        .args = .init(.{
            .w = stockArg(K, .buffer_ro, .only(.uint32)),
            .scales = stockArg(K, .buffer_ro, .only(.bfloat16)),
            .biases = stockArg(K, .buffer_ro, .only(.bfloat16)),
            .x = stockArg(K, .buffer_ro, .only(.bfloat16)),
            .y = stockArg(K, .buffer_wo, .fromSlice(&.{ .bfloat16, .float32 })),
        }),
        .kernels = .initFill(kernels),
        .dims = qmmDims,
    };
}

pub const qmm_bf16_nax_contract = qmmBf16Contract(QmmBf16NaxKernel, &QMM_NAX_BF16_KERNELS);
pub const qmm_bf16_plain_contract = qmmBf16Contract(QmmBf16PlainKernel, &QMM_BF16_KERNELS);
pub const qmv_bf16_contract = qmmBf16Contract(QmvBf16Kernel, &QMV_BF16_KERNELS);
pub const qmv_wide_bf16_contract = qmmBf16Contract(QmvWideBf16Kernel, &QMV_WIDE_BF16_KERNELS);

fn qmmF32Contract(comptime K: type, comptime kernels: []const [:0]const u8) op_contract.OpContract(QmmArg, K, QmmDims, QmmDims) {
    return .{
        .args = .init(.{
            .w = stockArg(K, .buffer_ro, .only(.uint32)),
            .scales = stockArg(K, .buffer_ro, .only(.float32)),
            .biases = stockArg(K, .buffer_ro, .only(.float32)),
            .x = stockArg(K, .buffer_ro, .only(.float32)),
            .y = stockArg(K, .buffer_wo, .only(.float32)),
        }),
        .kernels = .initFill(kernels),
        .dims = qmmDims,
    };
}

pub const qmm_f32_nax_contract = qmmF32Contract(QmmF32NaxKernel, &QMM_NAX_F32_KERNELS);
pub const qmm_f32_plain_contract = qmmF32Contract(QmmF32PlainKernel, &QMM_F32_KERNELS);
pub const qmv_f32_contract = qmmF32Contract(QmvF32Kernel, &QMV_F32_KERNELS);
pub const qmv_wide_f32_contract = qmmF32Contract(QmvWideF32Kernel, &QMV_WIDE_F32_KERNELS);

fn qmmF16Contract(comptime K: type, comptime kernels: []const [:0]const u8) op_contract.OpContract(QmmArg, K, QmmDims, QmmDims) {
    return .{
        .args = .init(.{
            .w = stockArg(K, .buffer_ro, .only(.uint32)),
            .scales = stockArg(K, .buffer_ro, .only(.float16)),
            .biases = stockArg(K, .buffer_ro, .only(.float16)),
            .x = stockArg(K, .buffer_ro, .only(.float16)),
            .y = stockArg(K, .buffer_wo, .fromSlice(&.{ .float16, .float32 })),
        }),
        .kernels = .initFill(kernels),
        .dims = qmmDims,
    };
}

pub const qmm_f16_nax_contract = qmmF16Contract(QmmF16NaxKernel, &QMM_NAX_F16_KERNELS);
pub const qmm_f16_plain_contract = qmmF16Contract(QmmF16PlainKernel, &QMM_F16_KERNELS);
pub const qmv_f16_contract = qmmF16Contract(QmvF16Kernel, &QMV_F16_KERNELS);
pub const qmv_wide_f16_contract = qmmF16Contract(QmvWideF16Kernel, &QMV_WIDE_F16_KERNELS);

pub const qmm_fp_contract: op_contract.OpContract(QmmArg, QmmFpRoute, QmmDims, QmmDims) = .{
    .args = .init(.{
        .w = stockBatchedInputArg(QmmFpRoute, .only(.uint32)),
        .scales = stockBatchedInputArg(QmmFpRoute, .only(.uint8)),
        .biases = stockBatchedInputArg(QmmFpRoute, .fromSlice(&.{ .uint8, .float32 })),
        .x = stockBatchedInputArg(QmmFpRoute, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
        .y = stockArg(QmmFpRoute, .buffer_wo, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
    }),
    .kernels = blk: {
        @setEvalBranchQuota(2_000_000);
        break :blk .init(.{
            .f32 = comptimeFpQmmKernels(.float32),
            .f16 = comptimeFpQmmKernels(.float16),
            .bf16 = comptimeFpQmmKernels(.bfloat16),
        });
    },
    .dims = qmmBatchedDims,
};

pub const qmm_fp_nax_contract: op_contract.OpContract(QmmArg, QmmFpNaxRoute, QmmDims, QmmDims) = .{
    .args = .init(.{
        .w = stockBatchedInputArg(QmmFpNaxRoute, .only(.uint32)),
        .scales = stockBatchedInputArg(QmmFpNaxRoute, .only(.uint8)),
        .biases = stockBatchedInputArg(QmmFpNaxRoute, .fromSlice(&.{ .uint8, .float32 })),
        .x = stockBatchedInputArg(QmmFpNaxRoute, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
        .y = stockArg(QmmFpNaxRoute, .buffer_wo, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
    }),
    .kernels = .init(.{
        .f32 = comptimeFpQmmNaxKernels(.float32),
        .f16 = comptimeFpQmmNaxKernels(.float16),
        .bf16 = comptimeFpQmmNaxKernels(.bfloat16),
    }),
    .dims = qmmBatchedDims,
};

fn makeQmmAllAffineContract(comptime dt: FloatDType) op_contract.OpContract(QmmArg, QmmAllAffineRoute, QmmDims, QmmDims) {
    const dt_set = op_contract.DTypeSet.only(dt.toDType());
    const y_set = if (dt == .float32) dt_set else op_contract.DTypeSet.fromSlice(&.{ dt.toDType(), .float32 });
    return .{
        .args = .init(.{
            .w = stockBatchedInputArg(QmmAllAffineRoute, .only(.uint32)),
            .scales = stockBatchedInputArg(QmmAllAffineRoute, dt_set),
            .biases = stockBatchedInputArg(QmmAllAffineRoute, dt_set),
            .x = stockBatchedInputArg(QmmAllAffineRoute, dt_set),
            .y = stockArg(QmmAllAffineRoute, .buffer_wo, y_set),
        }),
        .kernels = blk: {
            @setEvalBranchQuota(2_000_000);
            break :blk .init(.{
                .t = comptimeAllAffineQmmTKernels(dt),
                .n = comptimeAllAffineQmmNKernels(dt),
                .qmv0 = comptimeAllAffineQmvKernels(dt, 0),
                .qmv1 = comptimeAllAffineQmvKernels(dt, 1),
                .wide0 = comptimeAllAffineQmvWideKernels(dt, 0),
                .wide1 = comptimeAllAffineQmvWideKernels(dt, 1),
            });
        },
        .dims = qmmBatchedDims,
    };
}

pub const qmm_all_affine_f32_contract = makeQmmAllAffineContract(.float32);
pub const qmm_all_affine_f16_contract = makeQmmAllAffineContract(.float16);
pub const qmm_all_affine_bf16_contract = makeQmmAllAffineContract(.bfloat16);

pub const qmm_all_affine_nax_contract: op_contract.OpContract(QmmArg, QmmAllAffineNaxRoute, QmmDims, QmmDims) = .{
    .args = .init(.{
        .w = stockBatchedInputArg(QmmAllAffineNaxRoute, .only(.uint32)),
        .scales = stockBatchedInputArg(QmmAllAffineNaxRoute, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
        .biases = stockBatchedInputArg(QmmAllAffineNaxRoute, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
        .x = stockBatchedInputArg(QmmAllAffineNaxRoute, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
        .y = stockArg(QmmAllAffineNaxRoute, .buffer_wo, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
    }),
    .kernels = blk: {
        @setEvalBranchQuota(2_000_000);
        break :blk .init(.{
            .f32_0 = comptimeAllAffineNaxKernels(.float32, 0),
            .f32_1 = comptimeAllAffineNaxKernels(.float32, 1),
            .f16_0 = comptimeAllAffineNaxKernels(.float16, 0),
            .f16_1 = comptimeAllAffineNaxKernels(.float16, 1),
            .bf16_0 = comptimeAllAffineNaxKernels(.bfloat16, 0),
            .bf16_1 = comptimeAllAffineNaxKernels(.bfloat16, 1),
        });
    },
    .dims = qmmBatchedDims,
};

const SplitKAccumArg = enum { partials, y };
const SplitKAccumRoute = enum { accum_f16, accum_bf16, accum_f32 };
const SplitKAccumDims = struct { m: u32, n: u32, split_k: u32, dtype: FloatDType };
/// Both kinds of GPU run this kernel, so it lives in the unit that compiles without Metal 4.
pub const SPLITK_ACCUM_UNIT: metal_units.UnitId = .kg_gather_quantized_qmm;
const SPLITK_ACCUM_F16_KERNEL: [:0]const u8 = "steel_gemm_splitk_accum_float16_float32";
const SPLITK_ACCUM_BF16_KERNEL: [:0]const u8 = "steel_gemm_splitk_accum_bfloat16_float32";
const SPLITK_ACCUM_F32_KERNEL: [:0]const u8 = "steel_gemm_splitk_accum_float32_float32";

fn splitKAccumDims(facts: *const op_contract.Facts(SplitKAccumArg), d: SplitKAccumDims) op_contract.Error!op_contract.Need(SplitKAccumArg, SplitKAccumDims) {
    if (d.m == 0 or d.n == 0 or d.split_k < 2) return error.InvalidShape;
    if (facts.get(.partials).?.dtype != .float32) return error.InvalidDType;
    if (facts.get(.y).?.dtype != d.dtype.toDType()) return error.InvalidDType;
    const mn = try op_contract.checkedMulU64(d.m, d.n);
    return .{ .dims = d, .elems = .init(.{ .partials = try op_contract.checkedMulU64(mn, d.split_k), .y = mn }) };
}

pub const splitk_accum_contract: op_contract.OpContract(SplitKAccumArg, SplitKAccumRoute, SplitKAccumDims, SplitKAccumDims) = .{
    .args = .init(.{
        .partials = stockArg(SplitKAccumRoute, .buffer_ro, .only(.float32)),
        .y = stockArg(SplitKAccumRoute, .buffer_wo, .fromSlice(&.{ .float16, .bfloat16, .float32 })),
    }),
    .kernels = .init(.{
        .accum_f16 = &.{SPLITK_ACCUM_F16_KERNEL},
        .accum_bf16 = &.{SPLITK_ACCUM_BF16_KERNEL},
        .accum_f32 = &.{SPLITK_ACCUM_F32_KERNEL},
    }),
    .dims = splitKAccumDims,
};

const QmmIntQuantArg = enum { x, x_q, x_s };
const QmmIntQuantRoute = enum { bf16 };
const QmmIntQuantDims = struct { m: u32, rows: u32, k: u32, group_size: u32, bits: u32 };

fn qmmIntQuantDims(facts: *const op_contract.Facts(QmmIntQuantArg), d: QmmIntQuantDims) op_contract.Error!op_contract.Need(QmmIntQuantArg, QmmIntQuantDims) {
    if (d.m == 0 or d.rows < d.m or d.k == 0 or (d.k % 64) != 0) return error.InvalidShape;
    if (d.group_size != 64 and d.group_size != 128) return error.InvalidShape;
    if (d.bits != 4 and d.bits != 6 and d.bits != 8) return error.InvalidShape;
    if ((d.k % d.group_size) != 0) return error.InvalidShape;
    if (facts.get(.x).?.dtype != .bfloat16) return error.InvalidDType;
    if (facts.get(.x_q).?.dtype != .int8) return error.InvalidDType;
    if (facts.get(.x_s).?.dtype != .float32) return error.InvalidDType;
    const x_elems = try op_contract.checkedMulU64(d.m, d.k);
    const xq_elems = try op_contract.checkedMulU64(d.rows, d.k);
    const xs_cols = try op_contract.checkedMulU64(2, d.k / d.group_size);
    const xs_elems = try op_contract.checkedMulU64(d.rows, xs_cols);
    return .{ .dims = d, .elems = .init(.{ .x = x_elems, .x_q = xq_elems, .x_s = xs_elems }) };
}

const QMM_INT_QUANT_KERNELS = [_][:0]const u8{
    "affine_quantize_rows_bfloat16_t_gs_64_b_4",
    "affine_quantize_rows_bfloat16_t_gs_64_b_6",
    "affine_quantize_rows_bfloat16_t_gs_64_b_8",
    "affine_quantize_rows_bfloat16_t_gs_128_b_4",
    "affine_quantize_rows_bfloat16_t_gs_128_b_6",
    "affine_quantize_rows_bfloat16_t_gs_128_b_8",
};

pub const qmm_int_quant_contract: op_contract.OpContract(QmmIntQuantArg, QmmIntQuantRoute, QmmIntQuantDims, QmmIntQuantDims) = .{
    .args = .init(.{
        .x = stockArg(QmmIntQuantRoute, .buffer_ro, .only(.bfloat16)),
        .x_q = stockArg(QmmIntQuantRoute, .buffer_wo, .only(.int8)),
        .x_s = stockArg(QmmIntQuantRoute, .buffer_wo, .only(.float32)),
    }),
    .kernels = .init(.{ .bf16 = &QMM_INT_QUANT_KERNELS }),
    .dims = qmmIntQuantDims,
};

const QmmIntNaxArg = enum { w, scales, biases, x_q, x_s, y };
const QmmIntNaxRoute = enum { bf16 };
const QmmIntNaxDims = struct { m: u32, rows: u32, n: u32, k: u32, split_k: u32, group_size: u32, bits: u32 };

fn qmmIntNaxDims(facts: *const op_contract.Facts(QmmIntNaxArg), d: QmmIntNaxDims) op_contract.Error!op_contract.Need(QmmIntNaxArg, QmmIntNaxDims) {
    if (d.m == 0 or d.rows < d.m or d.n == 0 or d.k == 0 or d.split_k == 0) return error.InvalidShape;
    if ((d.k % 64) != 0 or (d.n % 64) != 0) return error.InvalidShape;
    if (d.group_size != 64 and d.group_size != 128) return error.InvalidShape;
    if (d.bits != 4 and d.bits != 6 and d.bits != 8) return error.InvalidShape;
    if ((d.k % d.group_size) != 0) return error.InvalidShape;
    if (d.split_k > 1 and (d.k % (d.split_k * @max(64, d.group_size))) != 0) return error.InvalidShape;
    const expected_y: ext.DType = if (d.split_k > 1) .float32 else .bfloat16;
    if (facts.get(.y).?.dtype != expected_y) return error.InvalidDType;
    const w_packed_cols = try op_contract.checkedMulU64(d.k, d.bits) / 32;
    const w_elems = try op_contract.checkedMulU64(d.n, w_packed_cols);
    const s_elems = try op_contract.checkedMulU64(d.n, d.k / d.group_size);
    const xq_elems = try op_contract.checkedMulU64(d.rows, d.k);
    const xs_elems = try op_contract.checkedMulU64(d.rows, try op_contract.checkedMulU64(2, d.k / d.group_size));
    const mn = try op_contract.checkedMulU64(d.m, d.n);
    const y_elems = try op_contract.checkedMulU64(mn, d.split_k);
    return .{ .dims = d, .elems = .init(.{
        .w = w_elems,
        .scales = s_elems,
        .biases = s_elems,
        .x_q = xq_elems,
        .x_s = xs_elems,
        .y = y_elems,
    }) };
}

const QMM_INT_NAX_KERNELS = [_][:0]const u8{
    "affine_qmm_t_int_nax_bfloat16_t_gs_64_b_4",
    "affine_qmm_t_int_nax_bfloat16_t_gs_64_b_6",
    "affine_qmm_t_int_nax_bfloat16_t_gs_64_b_8",
    "affine_qmm_t_int_nax_bfloat16_t_gs_128_b_4",
    "affine_qmm_t_int_nax_bfloat16_t_gs_128_b_6",
    "affine_qmm_t_int_nax_bfloat16_t_gs_128_b_8",
    "affine_qmm_t_int_nax_splitk_bfloat16_t_gs_64_b_4",
    "affine_qmm_t_int_nax_splitk_bfloat16_t_gs_64_b_6",
    "affine_qmm_t_int_nax_splitk_bfloat16_t_gs_64_b_8",
    "affine_qmm_t_int_nax_splitk_bfloat16_t_gs_128_b_4",
    "affine_qmm_t_int_nax_splitk_bfloat16_t_gs_128_b_6",
    "affine_qmm_t_int_nax_splitk_bfloat16_t_gs_128_b_8",
};

pub const qmm_int_nax_contract: op_contract.OpContract(QmmIntNaxArg, QmmIntNaxRoute, QmmIntNaxDims, QmmIntNaxDims) = .{
    .args = .init(.{
        .w = stockArg(QmmIntNaxRoute, .buffer_ro, .only(.uint32)),
        .scales = stockArg(QmmIntNaxRoute, .buffer_ro, .only(.bfloat16)),
        .biases = stockArg(QmmIntNaxRoute, .buffer_ro, .only(.bfloat16)),
        .x_q = stockArg(QmmIntNaxRoute, .buffer_ro, .only(.int8)),
        .x_s = stockArg(QmmIntNaxRoute, .buffer_ro, .only(.float32)),
        .y = stockArg(QmmIntNaxRoute, .buffer_wo, .fromSlice(&.{ .bfloat16, .float32 })),
    }),
    .kernels = .init(.{ .bf16 = &QMM_INT_NAX_KERNELS }),
    .dims = qmmIntNaxDims,
};

/// Encodes Stock MLX 0.33.0 opt-in int8-activation NAX affine `quantized_matmul` (`quantized.cpp:1154-1291`, `#1501`):
/// Pass 1 (`affine_quantize_rows`) quantizes `x` to `(x_q, x_s)`; Pass 2 (`affine_qmm_t_int_nax[_splitk]`)
/// runs the int8 NAX GEMM; Pass 3 (`steel_gemm_splitk_accum`) reduces `partials -> y_out` when `split_k > 1`.
pub fn encodeQmmIntNax(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: QmmPlan,
    x: ext.Tensor,
    w: ext.Tensor,
    scales: ext.Tensor,
    biases: ext.Tensor,
    x_q: ext.Tensor,
    x_s: ext.Tensor,
    partials: ?ext.Tensor,
    y_out: ext.Tensor,
    m_rows: u32,
    n: i32,
    k: i32,
) ext.Error!void {
    if (!plan.is_int_nax or n <= 0 or k <= 0) return ext.Error.InvalidShape;
    try plan.checkWeight(n, k);
    const m = std.math.cast(i32, m_rows) orelse return ext.Error.InvalidShape;
    const n_u: u32 = @intCast(n);
    const k_u: u32 = @intCast(k);
    const rows: u32 = root.types.ceilDiv(m_rows, 64) * 64;
    const split_k: i32 = @intCast(plan.split_k);
    const dst = if (plan.split_k > 1) partials orelse return ext.Error.InvalidShape else y_out;

    const q_facts: op_contract.Facts(QmmIntQuantArg) = .init(.{
        .x = x.facts(),
        .x_q = x_q.facts(),
        .x_s = x_s.facts(),
    });
    const q_ticket = (try op_contract.validate(&qmm_int_quant_contract, .bf16, &q_facts, .{
        .m = m_rows,
        .rows = rows,
        .k = k_u,
        .group_size = plan.group_size,
        .bits = plan.bits,
    })).ticket();

    const gemm_facts: op_contract.Facts(QmmIntNaxArg) = .init(.{
        .w = w.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .x_q = x_q.facts(),
        .x_s = x_s.facts(),
        .y = dst.facts(),
    });
    const gemm_ticket = (try op_contract.validate(&qmm_int_nax_contract, .bf16, &gemm_facts, .{
        .m = m_rows,
        .rows = rows,
        .n = n_u,
        .k = k_u,
        .split_k = plan.split_k,
        .group_size = plan.group_size,
        .bits = plan.bits,
    })).ticket();

    const needs_accum = plan.split_k > 1;
    const accum_v = if (needs_accum) blk: {
        const accum_facts: op_contract.Facts(SplitKAccumArg) = .init(.{ .partials = dst.facts(), .y = y_out.facts() });
        break :blk try op_contract.validate(&splitk_accum_contract, .accum_bf16, &accum_facts, .{
            .m = m_rows,
            .n = n_u,
            .split_k = plan.split_k,
            .dtype = .bfloat16,
        });
    } else null;

    // Pre-compile all pipelines before encoding Pass 1 so failures leave the encoder clean.
    const unit_src = metal_units.get(plan.unit).source;
    const q_name = plan.quantizeRowsKernelName();
    const q_pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, unit_src, q_name.sliceZ(), plan.math_mode, &.none);
    const gemm_pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, unit_src, plan.kernel_name.sliceZ(), plan.math_mode, &.none);
    const accum_pso = if (needs_accum)
        try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(plan.accum_unit).source, plan.accumKernelName(), metal_units.get(plan.accum_unit).modes[0], &.none)
    else
        null;

    // Pass 1: affine_quantize_rows (`quantized.cpp:1184-1193`).
    try enc.bindPipeline(q_ticket, q_pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(x_q, 1);
    try enc.setTensor(x_s, 2);
    try enc.setValue(i32, &k, 3);
    const tx: u32 = ((k_u / 8 + 31) / 32) * 32;
    try enc.launchThreads(q_ticket, .{ tx, m_rows, 1 }, .{ @min(tx, 256), 1, 1 });

    // Pass 2: affine_qmm_t_int_nax[_splitk] (`quantized.cpp:1254-1275`).
    enc.memoryBarrierBuffers();
    try enc.bindPipeline(gemm_ticket, gemm_pso);
    try enc.setTensorReadOnly(w, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(x_q, 3);
    try enc.setTensorReadOnly(x_s, 4);
    try enc.setTensor(dst, 5);
    try enc.setValue(i32, &k, 6);
    try enc.setValue(i32, &n, 7);
    try enc.setValue(i32, &m, 8);
    const partition_stride: i32 = if (needs_accum) std.math.mul(i32, m, n) catch return ext.Error.InvalidShape else 0;
    if (needs_accum) {
        const k_partition = @divExact(k, split_k);
        try enc.setValue(i32, &k_partition, 9);
        try enc.setValue(i32, &partition_stride, 10);
    }
    try enc.launchThreadgroups(gemm_ticket, plan.grid, plan.group_dims);
    if (!needs_accum) return;

    // Pass 3: steel_gemm_splitk_accum (`quantized.cpp:1277-1291`).
    enc.memoryBarrierBuffers();
    const av = accum_v.?;
    const apso = accum_pso.?;
    try enc.bindPipeline(av.ticket(), apso);
    try enc.setTensorReadOnly(dst, 0);
    try enc.setTensor(y_out, 1);
    try enc.setValue(i32, &split_k, 2);
    try enc.setValue(i32, &partition_stride, 3);
    try enc.setValue(i32, &n, 4);
    const grid: [3]u32 = .{ n_u, m_rows, 1 };
    try enc.launchThreads(av.ticket(), grid, getBlockDims2d(grid[0], grid[1], apso.max_tg_threads));
}

/// Encodes stock MLX 0.33.0 quantized matmul kernels:
/// - `transpose=true`: `qmv_quad`, `qmv`, `qmv_fast`, `qmv_wide`, `qmv_mma`, `qmv_nax`, `qmm_t`,
///   `qmm_t_nax`, `qmm_t_splitk`, or `qmm_t_nax_splitk` (with its `steel_gemm_splitk_accum` pass).
/// - `transpose=false`: `qmm_n`, `qmm_n_nax`, `qvm`, or `qvm_splitk` pass 1 (caller reduces
///   `partials` along axis 0 via `mlx_sum_axis`, matching `quantized.cpp:940-945`).
pub fn encodeQmm(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: QmmPlan,
    x: ext.Tensor,
    w: ext.Tensor,
    scales: ext.Tensor,
    biases: ext.Tensor,
    partials: ?ext.Tensor,
    y_out: ext.Tensor,
    m_rows: u32,
    n: i32,
    k: i32,
) ext.Error!void {
    if (n <= 0 or k <= 0) return ext.Error.InvalidShape;
    try plan.checkWeight(n, k);
    const m = std.math.cast(i32, m_rows) orelse return ext.Error.InvalidShape;
    const split_k: i32 = @intCast(plan.split_k);
    const dst = if (plan.split_k > 1) partials orelse return ext.Error.InvalidShape else y_out;
    const facts: op_contract.Facts(QmmArg) = .init(.{
        .w = w.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .x = x.facts(),
        .y = dst.facts(),
    });
    const dims: QmmDims = .{
        .mode = plan.mode,
        .b = plan.batch_size,
        .m = m_rows,
        .n = @intCast(n),
        .k = @intCast(k),
        .split_k = plan.split_k,
        .bits = plan.bits,
        .group_size = plan.group_size,
        .dtype = plan.dtype,
        .transpose = plan.transpose,
        .has_global_scale = plan.has_global_scale,
    };
    const fp_route: QmmFpRoute = switch (plan.dtype) {
        .float32 => .f32,
        .float16 => .f16,
        .bfloat16 => .bf16,
    };
    const fp_nax_route: QmmFpNaxRoute = switch (plan.dtype) {
        .float32 => .f32,
        .float16 => .f16,
        .bfloat16 => .bf16,
    };
    const all_affine_route: QmmAllAffineRoute = if (!plan.transpose)
        .n
    else if (!plan.takes_m)
        (if (plan.batched) .qmv1 else .qmv0)
    else if (plan.is_qmv_wide)
        (if (plan.batched) .wide1 else .wide0)
    else
        .t;
    const all_affine_nax_route: QmmAllAffineNaxRoute = switch (plan.dtype) {
        .float32 => if (plan.batched) .f32_1 else .f32_0,
        .float16 => if (plan.batched) .f16_1 else .f16_0,
        .bfloat16 => if (plan.batched) .bf16_1 else .bf16_0,
    };
    const ticket = switch (plan.unit) {
        .kg_gather_quantized_qmm => (try op_contract.validate(&qmm_bf16_plain_contract, .qmm_bf16, &facts, dims)).ticket(),
        .kg_gather_quantized_qmm_nax => (try op_contract.validate(&qmm_bf16_nax_contract, .nax_bf16, &facts, dims)).ticket(),
        .kg_gather_quantized_qmv_bf16 => if (plan.is_qmv_wide)
            (try op_contract.validate(&qmv_wide_bf16_contract, .qmv_wide_bf16, &facts, dims)).ticket()
        else
            (try op_contract.validate(&qmv_bf16_contract, .qmv_bf16, &facts, dims)).ticket(),
        .kg_gather_quantized_qmm_f32 => (try op_contract.validate(&qmm_f32_plain_contract, .qmm_f32, &facts, dims)).ticket(),
        .kg_gather_quantized_qmm_f32_nax => (try op_contract.validate(&qmm_f32_nax_contract, .nax_f32, &facts, dims)).ticket(),
        .kg_gather_quantized_qmv_f32 => if (plan.is_qmv_wide)
            (try op_contract.validate(&qmv_wide_f32_contract, .qmv_wide_f32, &facts, dims)).ticket()
        else
            (try op_contract.validate(&qmv_f32_contract, .qmv_f32, &facts, dims)).ticket(),
        .kg_gather_quantized_qmm_f16 => (try op_contract.validate(&qmm_f16_plain_contract, .qmm_f16, &facts, dims)).ticket(),
        .kg_gather_quantized_qmm_f16_nax => (try op_contract.validate(&qmm_f16_nax_contract, .nax_f16, &facts, dims)).ticket(),
        .kg_gather_quantized_qmv_f16 => if (plan.is_qmv_wide)
            (try op_contract.validate(&qmv_wide_f16_contract, .qmv_wide_f16, &facts, dims)).ticket()
        else
            (try op_contract.validate(&qmv_f16_contract, .qmv_f16, &facts, dims)).ticket(),
        .kg_ops_mlx_all_quantized => switch (plan.dtype) {
            .float32 => (try op_contract.validate(&qmm_all_affine_f32_contract, all_affine_route, &facts, dims)).ticket(),
            .float16 => (try op_contract.validate(&qmm_all_affine_f16_contract, all_affine_route, &facts, dims)).ticket(),
            .bfloat16 => (try op_contract.validate(&qmm_all_affine_bf16_contract, all_affine_route, &facts, dims)).ticket(),
        },
        .kg_ops_mlx_all_quantized_nax => (try op_contract.validate(&qmm_all_affine_nax_contract, all_affine_nax_route, &facts, dims)).ticket(),
        .kg_ops_mlx_all_fp_quantized => (try op_contract.validate(&qmm_fp_contract, fp_route, &facts, dims)).ticket(),
        .kg_ops_mlx_all_fp_quantized_nax => (try op_contract.validate(&qmm_fp_nax_contract, fp_nax_route, &facts, dims)).ticket(),
        else => return ext.Error.InvalidShape,
    };
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(plan.unit).source, plan.kernel_name.sliceZ(), plan.math_mode, &.none);

    // Pre-validate and pre-compile pass 2 for transposed split-K before encoding pass 1.
    const needs_accum = plan.transpose and plan.split_k > 1;
    const accum_route: SplitKAccumRoute = switch (plan.dtype) {
        .float16 => .accum_f16,
        .bfloat16 => .accum_bf16,
        .float32 => .accum_f32,
    };
    const accum_m = std.math.mul(u32, plan.batch_size, m_rows) catch return ext.Error.InvalidShape;
    const accum_v = if (needs_accum) blk: {
        const accum_facts: op_contract.Facts(SplitKAccumArg) = .init(.{ .partials = dst.facts(), .y = y_out.facts() });
        break :blk try op_contract.validate(&splitk_accum_contract, accum_route, &accum_facts, .{
            .m = accum_m,
            .n = @intCast(n),
            .split_k = plan.split_k,
            .dtype = plan.dtype,
        });
    } else null;
    const accum_pso = if (needs_accum)
        try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(plan.accum_unit).source, plan.accumKernelName(), metal_units.get(plan.accum_unit).modes[0], &.none)
    else
        null;

    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(w, 0);
    try enc.setTensorReadOnly(scales, 1);
    if (!plan.has_third_input) {
        // `fp_qmv_quad` has no `biases`/`global_scale` slot (`fp_quantized.h:1328-1335`).
        try enc.setTensorReadOnly(x, 2);
        try enc.setTensor(dst, 3);
        try enc.setValue(i32, &k, 4);
        try enc.setValue(i32, &n, 5);
        if (plan.batched) {
            if (x.ndim < 3 or w.ndim < 3) return ext.Error.InvalidShape;
            const x_bnd: i32 = @intCast(x.ndim - 2);
            const w_bnd: i32 = @intCast(w.ndim - 2);
            try enc.setValue(i32, &x_bnd, 6);
            try enc.setValue([MAX_DIMS]i32, &x.shape, 7);
            try enc.setValue([MAX_DIMS]i64, &x.strides, 8);
            try enc.setValue(i32, &w_bnd, 9);
            try enc.setValue([MAX_DIMS]i32, &w.shape, 10);
            try enc.setValue([MAX_DIMS]i64, &w.strides, 11);
            try enc.setValue([MAX_DIMS]i64, &scales.strides, 12);
        }
        try enc.launchThreadgroups(ticket, plan.grid, plan.group_dims);
        return;
    }
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(dst, 4);

    if (plan.isQvmSplitK()) {
        // quantized.cpp:826-937 (batched or B == 1): split K into `split_k` partitions of `split_d`
        // with a possibly shorter final block.
        const split_d: i32 = @divTrunc(k + split_k - 1, split_k);
        const final_block_size: i32 = k - (split_k - 1) * split_d;
        const n_u32: u32 = @intCast(n);
        const w_packed_cols: i32 = @intCast((@as(u64, n_u32) * plan.bits) / 32);
        const s_cols: i32 = @intCast(n_u32 / plan.group_size);
        const x_orig_bnd: usize = if (plan.batched and x.ndim > 2) x.ndim - 2 else 0;
        const w_orig_bnd: usize = if (plan.batched and w.ndim > 2) w.ndim - 2 else 0;
        if (x_orig_bnd + 3 > MAX_DIMS or w_orig_bnd + 3 > MAX_DIMS) return ext.Error.InvalidShape;
        const x_batch_ndims: i32 = @intCast(x_orig_bnd + 1);
        const w_batch_ndims: i32 = @intCast(w_orig_bnd + 1);
        var x_shape: [MAX_DIMS]i32 = @splat(0);
        var x_strides: [MAX_DIMS]i64 = @splat(0);
        for (0..x_orig_bnd) |bi| {
            x_shape[bi] = x.shape[bi];
            x_strides[bi] = x.strides[bi];
        }
        x_shape[x_orig_bnd] = split_k;
        x_shape[x_orig_bnd + 1] = m;
        x_shape[x_orig_bnd + 2] = @divTrunc(k, split_k);
        x_strides[x_orig_bnd] = split_d;
        x_strides[x_orig_bnd + 1] = split_d;
        x_strides[x_orig_bnd + 2] = 1;

        var w_shape: [MAX_DIMS]i32 = @splat(0);
        var w_strides: [MAX_DIMS]i64 = @splat(0);
        var s_strides: [MAX_DIMS]i64 = @splat(0);
        var b_strides: [MAX_DIMS]i64 = @splat(0);
        for (0..w_orig_bnd) |bi| {
            w_shape[bi] = w.shape[bi];
            w_strides[bi] = w.strides[bi];
            s_strides[bi] = scales.strides[bi];
            b_strides[bi] = biases.strides[bi];
        }
        w_shape[w_orig_bnd] = split_k;
        w_shape[w_orig_bnd + 1] = @divTrunc(k, split_k);
        w_shape[w_orig_bnd + 2] = w_packed_cols;
        w_strides[w_orig_bnd] = @as(i64, split_d) * @as(i64, w_packed_cols);
        w_strides[w_orig_bnd + 1] = w_packed_cols;
        w_strides[w_orig_bnd + 2] = 1;
        s_strides[w_orig_bnd] = @as(i64, split_d) * @as(i64, s_cols);
        s_strides[w_orig_bnd + 1] = s_cols;
        s_strides[w_orig_bnd + 2] = 1;
        b_strides[w_orig_bnd] = @as(i64, split_d) * @as(i64, s_cols);
        b_strides[w_orig_bnd + 1] = s_cols;
        b_strides[w_orig_bnd + 2] = 1;

        try enc.setValue(i32, &split_d, 5);
        try enc.setValue(i32, &n, 6);
        try enc.setValue(i32, &x_batch_ndims, 7);
        try enc.setValue([MAX_DIMS]i32, &x_shape, 8);
        try enc.setValue([MAX_DIMS]i64, &x_strides, 9);
        try enc.setValue(i32, &w_batch_ndims, 10);
        try enc.setValue([MAX_DIMS]i32, &w_shape, 11);
        try enc.setValue([MAX_DIMS]i64, &w_strides, 12);
        try enc.setValue([MAX_DIMS]i64, &s_strides, 13);
        if (plan.mode == .affine) {
            try enc.setValue([MAX_DIMS]i64, &b_strides, 14);
            try enc.setValue(i32, &final_block_size, 15);
        } else {
            // `fp_qvm_splitk` has no `b_strides` parameter (`fp_quantized.h:1807-1823`).
            try enc.setValue(i32, &final_block_size, 14);
        }
        try enc.launchThreadgroups(ticket, plan.grid, plan.group_dims);
        return;
    }

    try enc.setValue(i32, &k, 5);
    try enc.setValue(i32, &n, 6);
    var slot: u32 = 7;
    if (plan.takes_m) {
        try enc.setValue(i32, &m, slot);
        slot += 1;
    }
    if (plan.batched) {
        if (x.ndim < 3 or w.ndim < 3) return ext.Error.InvalidShape;
        const x_bnd: i32 = @intCast(x.ndim - 2);
        const w_bnd: i32 = @intCast(w.ndim - 2);
        try enc.setValue(i32, &x_bnd, slot);
        slot += 1;
        try enc.setValue([MAX_DIMS]i32, &x.shape, slot);
        slot += 1;
        try enc.setValue([MAX_DIMS]i64, &x.strides, slot);
        slot += 1;
        try enc.setValue(i32, &w_bnd, slot);
        slot += 1;
        try enc.setValue([MAX_DIMS]i32, &w.shape, slot);
        slot += 1;
        try enc.setValue([MAX_DIMS]i64, &w.strides, slot);
        slot += 1;
        try enc.setValue([MAX_DIMS]i64, &scales.strides, slot);
        slot += 1;
        if (plan.mode == .affine) {
            try enc.setValue([MAX_DIMS]i64, &biases.strides, slot);
            slot += 1;
        }
    }
    const partition_stride: i32 = if (needs_accum) std.math.mul(i32, m, n) catch return ext.Error.InvalidShape else 0;
    if (needs_accum) {
        const k_partition = @divExact(k, split_k);
        try enc.setValue(i32, &k_partition, 8);
        try enc.setValue(i32, &partition_stride, 9);
    }
    try enc.launchThreadgroups(ticket, plan.grid, plan.group_dims);
    if (!needs_accum) return;

    enc.memoryBarrierBuffers();
    const av = accum_v.?;
    const apso = accum_pso.?;
    try enc.bindPipeline(av.ticket(), apso);
    try enc.setTensorReadOnly(dst, 0);
    try enc.setTensor(y_out, 1);
    try enc.setValue(i32, &split_k, 2);
    try enc.setValue(i32, &partition_stride, 3);
    try enc.setValue(i32, &n, 4);
    const grid: [3]u32 = .{ @intCast(n), m_rows, 1 };
    try enc.launchThreads(av.ticket(), grid, getBlockDims2d(grid[0], grid[1], apso.max_tg_threads));
}
