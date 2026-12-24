//! Exact MLX NAX BF16 GEMM dispatch for Quicksilver (`MathOrder.mlx` 0-ULP bit-exact parity).
//!
//! Ports Apple MLX `matmul.cpp` (`steel_matmul_axpby` NAX cases 2, 3, and 4) for `M > 1`
//! BF16 matrix multiplications (`Y[M, N] = X[M, K] @ W[K, N]` NN or `X[M, K] @ W[N, K]^T` NT):
//!   - Case 2 (`thin`):   `gemm_thin_nax` (`UM=2, UN=2, SM=1, SN=1|2, KS=4|2, BK=64`)
//!   - Case 3 (`splitk`): `gemm_splitk_nax` (`64x64x256_2x2`) + `gemm_splitk_accum` (`f32 -> bf16`)
//!   - Case 4 (`fused`):  `gemm_fused_nax` (M5 Ultra `128x64x512` / `64x128x512`; Max/Pro `64x128x256`)
//!
//! Pipeline math mode is owned by `math_mode.resolvePrimaryMode` (`.native` uses the units'
//! declared `.precise` primary mode under both `.fast_lossless` and `.mlx`, `#520` MM-2b;
//! `.mlx_abi` compiles `.mlx_stock`), and kernels require `dev.info.supportsNax()` (Metal 4.0 / Apple9+ / M5 NAX MPP).

const std = @import("std");
const op_contract = @import("op_contract");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");

const Error = types.Error;
const Tensor = types.Tensor;
const Device = device.Device;
const MathOrder = types.MathOrder;
const MathCaller = types.MathCaller;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const KernelBundle = device.KernelBundle;
const metal_units = @import("metal_units");

pub const THIN_SOURCE: []const u8 = metal_units.get(.qs_mlx_nax_gemm_thin).source;
pub const SPLITK_SOURCE: []const u8 = metal_units.get(.qs_mlx_nax_gemm_splitk).source;
pub const FUSED_SOURCE: []const u8 = metal_units.get(.qs_mlx_nax_gemm_fused).source;
pub const SPLITK_ACCUM_SOURCE: []const u8 = metal_units.get(.qs_mlx_nax_splitk_accum).source;

const SpecBundle = struct {
    fn_name_z: [:0]const u8,
    source: []const u8,
};

pub const SplitkTileCfg = enum {
    bm64_bn64_bk256,
    bm128_bn64_bk512,
    bm64_bn128_bk512,
    bm128_bn128_bk512,
};

pub const SplitkTileInfo = struct {
    cfg: SplitkTileCfg,
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

/// Single-owner comptime tile geometry for every `SplitkTileCfg` (sourced from `metal_units`).
pub fn splitkTileInfo(cfg: SplitkTileCfg) SplitkTileInfo {
    const t = metal_units.nax_splitk_tiles[@intFromEnum(cfg)];
    return .{ .cfg = cfg, .bm = t.bm, .bn = t.bn, .bk = t.bk, .wm = t.wm, .wn = t.wn };
}

pub const FusedTileCfg = enum {
    bm128_bn128_bk512,
    bm128_bn64_bk512,
    bm64_bn128_bk512,
    bm64_bn128_bk256,
    bm64_bn128_bk64,
};

pub const FusedTileInfo = struct {
    cfg: FusedTileCfg,
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

/// Single-owner comptime tile geometry for every `FusedTileCfg` (sourced from `metal_units`).
pub fn fusedTileInfo(cfg: FusedTileCfg) FusedTileInfo {
    const t = metal_units.nax_fused_tiles[@intFromEnum(cfg)];
    return .{ .cfg = cfg, .bm = t.bm, .bn = t.bn, .bk = t.bk, .wm = t.wm, .wn = t.wn };
}

comptime {
    @setEvalBranchQuota(50_000);
    const splitk_vals = std.enums.values(SplitkTileCfg);
    if (splitk_vals.len != metal_units.nax_splitk_tiles.len) {
        @compileError("SplitkTileCfg must match metal_units.nax_splitk_tiles 1-to-1");
    }
    for (splitk_vals, metal_units.nax_splitk_tiles) |c, t| {
        const expected = std.fmt.comptimePrint("bm{d}_bn{d}_bk{d}", .{ t.bm, t.bn, t.bk });
        if (!std.mem.eql(u8, @tagName(c), expected)) {
            @compileError("SplitkTileCfg." ++ @tagName(c) ++ " does not match metal_units.nax_splitk_tiles entry " ++ expected);
        }
    }

    const fused_vals = std.enums.values(FusedTileCfg);
    if (fused_vals.len != metal_units.nax_fused_tiles.len) {
        @compileError("FusedTileCfg must match metal_units.nax_fused_tiles 1-to-1");
    }
    for (fused_vals, metal_units.nax_fused_tiles) |c, t| {
        const expected = std.fmt.comptimePrint("bm{d}_bn{d}_bk{d}", .{ t.bm, t.bn, t.bk });
        if (!std.mem.eql(u8, @tagName(c), expected)) {
            @compileError("FusedTileCfg." ++ @tagName(c) ++ " does not match metal_units.nax_fused_tiles entry " ++ expected);
        }
    }
}

fn comptimeSplitkSpec(comptime cfg: SplitkTileCfg, comptime tb: bool, comptime am: bool, comptime an: bool) SpecBundle {
    const fn_name_raw = comptime metal_units.naxGemmFnName(
        "qs_mlx_gemm_splitk_nax_",
        metal_units.nax_splitk_tiles[@intFromEnum(cfg)],
        tb,
        am,
        an,
    );
    return .{ .fn_name_z = fn_name_raw, .source = SPLITK_SOURCE };
}

fn selectSplitkSpecForCfg(comptime cfg: SplitkTileCfg, tb: bool, am: bool, an: bool) SpecBundle {
    const idx: u3 = (@as(u3, @intFromBool(tb)) << 2) | (@as(u3, @intFromBool(am)) << 1) | @as(u3, @intFromBool(an));
    return switch (idx) {
        0 => comptime comptimeSplitkSpec(cfg, false, false, false),
        1 => comptime comptimeSplitkSpec(cfg, false, false, true),
        2 => comptime comptimeSplitkSpec(cfg, false, true, false),
        3 => comptime comptimeSplitkSpec(cfg, false, true, true),
        4 => comptime comptimeSplitkSpec(cfg, true, false, false),
        5 => comptime comptimeSplitkSpec(cfg, true, false, true),
        6 => comptime comptimeSplitkSpec(cfg, true, true, false),
        7 => comptime comptimeSplitkSpec(cfg, true, true, true),
    };
}

fn selectSplitkSpec(cfg: SplitkTileCfg, tb: bool, am: bool, an: bool) SpecBundle {
    return switch (cfg) {
        inline else => |c| selectSplitkSpecForCfg(c, tb, am, an),
    };
}

fn comptimeFusedSpec(comptime cfg: FusedTileCfg, comptime tb: bool, comptime am: bool, comptime an: bool) SpecBundle {
    const fn_name_raw = comptime metal_units.naxGemmFnName(
        "qs_mlx_gemm_fused_nax_",
        metal_units.nax_fused_tiles[@intFromEnum(cfg)],
        tb,
        am,
        an,
    );
    return .{ .fn_name_z = fn_name_raw, .source = FUSED_SOURCE };
}

fn selectFusedSpecForCfg(comptime cfg: FusedTileCfg, tb: bool, am: bool, an: bool) SpecBundle {
    const idx: u3 = (@as(u3, @intFromBool(tb)) << 2) | (@as(u3, @intFromBool(am)) << 1) | @as(u3, @intFromBool(an));
    return switch (idx) {
        0 => comptime comptimeFusedSpec(cfg, false, false, false),
        1 => comptime comptimeFusedSpec(cfg, false, false, true),
        2 => comptime comptimeFusedSpec(cfg, false, true, false),
        3 => comptime comptimeFusedSpec(cfg, false, true, true),
        4 => comptime comptimeFusedSpec(cfg, true, false, false),
        5 => comptime comptimeFusedSpec(cfg, true, false, true),
        6 => comptime comptimeFusedSpec(cfg, true, true, false),
        7 => comptime comptimeFusedSpec(cfg, true, true, true),
    };
}

fn selectFusedSpec(cfg: FusedTileCfg, tb: bool, am: bool, an: bool) SpecBundle {
    return switch (cfg) {
        inline else => |c| selectFusedSpecForCfg(c, tb, am, an),
    };
}

pub const DispatchKind = enum {
    thin,
    splitk,
    fused,
};

pub const DeviceClass = enum {
    ultra,
    max_or_pro,
    base,
};

const QsMlxGemmParams = extern struct {
    M: i32,
    N: i32,
    K: i32,

    lda: i32,
    ldb: i32,
    ldd: i32,

    tiles_n: i32,
    tiles_m: i32,

    batch_stride_a: i64 = 0,
    batch_stride_b: i64 = 0,
    batch_stride_d: i64 = 0,

    swizzle_log: i32,
    gemm_k_iterations_aligned: i32,

    batch_ndim: i32 = 0,
    _pad: i32 = 0,
};

const QsMlxSplitKParams = extern struct {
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
    _pad: i32 = 0,
};

const QsMlxSplitKAccumParams = extern struct {
    k_partitions: i32,
    partition_stride: i32,
    ldd: i32,
    M: i32,
};

comptime {
    if (@sizeOf(QsMlxGemmParams) != 72) @compileError("QsMlxGemmParams ABI size mismatch");
    if (@offsetOf(QsMlxGemmParams, "batch_stride_a") != 32) @compileError("QsMlxGemmParams alignment mismatch");
    if (@offsetOf(QsMlxGemmParams, "swizzle_log") != 56) @compileError("QsMlxGemmParams swizzle_log offset mismatch");
    if (@sizeOf(QsMlxSplitKParams) != 56) @compileError("QsMlxSplitKParams ABI size mismatch");
    if (@sizeOf(QsMlxSplitKAccumParams) != 16) @compileError("QsMlxSplitKAccumParams ABI size mismatch");
}

const ceilDiv = types.ceilDiv;

/// Exact MLX `steel_gemm_splitk_axpby_nax` (`matmul.cpp:697-732`) tile selection.
pub fn selectSplitkTile(dev_class: DeviceClass, M: u32, N: u32, K: u32) SplitkTileInfo {
    var cfg: SplitkTileCfg = .bm128_bn128_bk512;
    if (dev_class == .ultra) {
        if (M <= 2048 and N <= 2048) {
            cfg = .bm64_bn64_bk256;
        } else if (N > M) {
            cfg = .bm128_bn64_bk512;
        } else {
            cfg = .bm64_bn128_bk512;
        }
    }
    const avg_mn: u64 = (@as(u64, M) + @as(u64, N)) / 2;
    if (avg_mn < 512 or K <= 4096) {
        cfg = .bm64_bn64_bk256;
    }
    return splitkTileInfo(cfg);
}

/// Exact MLX `steel_matmul_regular_axpby_nax` (`matmul.cpp:207-231`) tile selection.
pub fn selectFusedTile(dev_class: DeviceClass, M: u32, N: u32, K: u32) FusedTileInfo {
    const cfg: FusedTileCfg = switch (dev_class) {
        .base => .bm128_bn128_bk512,
        .max_or_pro => if (K >= 8192 and @as(u64, K) > @as(u64, M) + @as(u64, N))
            .bm64_bn128_bk64
        else
            .bm64_bn128_bk256,
        .ultra => if (N > M)
            .bm128_bn64_bk512
        else
            .bm64_bn128_bk512,
    };
    return fusedTileInfo(cfg);
}

/// Classify Apple Silicon SKU via the single-owner `capability.skuTier` (`DeviceInfo.skuTier`).
pub fn detectDeviceClassFromInfo(info: device.DeviceInfo) DeviceClass {
    return switch (info.skuTier()) {
        .ultra => .ultra,
        .max, .pro => .max_or_pro,
        .base => .base,
    };
}

pub fn detectDeviceClass(dev: Device) DeviceClass {
    return detectDeviceClassFromInfo(dev.info);
}

/// Exact MLX `matmul.cpp:995-1113` NAX GEMM dispatch selector for `M > 1`, `batch_size_out == 1`,
/// `transpose_a == false`, `bfloat16` output.
pub fn selectKind(M: u32, N: u32, K: u32, transpose_b: bool) DispatchKind {
    // Case 2: thin NAX (`matmul.cpp:995-997`)
    const ldb_ok = transpose_b or (@as(u64, K) * @as(u64, N) <= std.math.maxInt(i32));
    if ((N <= 64 or (M <= 64 and transpose_b)) and ldb_ok) {
        return .thin;
    }

    // Case 3: split-K NAX (`matmul.cpp:1050-1052`)
    const max_mn: u64 = @max(M, N);
    const k64: u64 = K;
    if (k64 >= 3 * max_mn or (max_mn <= 1024 and k64 > 2 * max_mn)) {
        return .splitk;
    }

    // Case 4: regular fused NAX (`matmul.cpp:1087-1113`)
    return .fused;
}

/// Exact MLX `steel_gemm_splitk_axpby_nax` (`matmul.cpp:699-739`) partition size along `K`.
pub fn splitKPartitionSize(dev_class: DeviceClass, M: u32, N: u32, K: u32) u32 {
    var part: u32 = 4096;
    if (dev_class == .ultra and M <= 2048 and N <= 2048) {
        part = 2048;
    }
    if (K <= 1024) {
        part = @max(@as(u32, 1), K / 2);
    } else if (K <= 2048) {
        part = 1024;
    } else if (K <= 4096) {
        part = 2048;
    }
    return part;
}

/// Number of `f32` scratch elements `[split_k_partitions, M, N]` required when split-K runs.
/// Returns `0` if the shape never selects `splitk` (either `N <= 64` or below the split-K K-ratio).
/// Uses M5 Ultra (`devc == 'd'`) partition sizing, which is exact on Ultra and a safe upper bound
/// on Max/Pro/Base GPUs.
pub fn splitKScratchElems(M: u32, N: u32, K: u32) usize {
    if (M == 0 or N == 0 or K == 0) return 0;
    if (selectKind(M, N, K, false) != .splitk) return 0;
    const part = splitKPartitionSize(.ultra, M, N, K);
    const partitions: usize = @intCast(ceilDiv(K, part));
    return partitions *| @as(usize, M) *| @as(usize, N);
}

/// Exact `f32` scratch element count taking `transpose_b` into account
/// (returns `0` whenever `selectKind(M, N, K, transpose_b) != .splitk`).
pub fn splitKScratchElemsFor(M: u32, N: u32, K: u32, transpose_b: bool) usize {
    if (M == 0 or N == 0 or K == 0) return 0;
    if (selectKind(M, N, K, transpose_b) != .splitk) return 0;
    return splitKScratchElems(M, N, K);
}

const PRIMARY_MODE = blk: {
    const m = metal_units.primaryMode(.qs_mlx_nax_gemm_thin);
    std.debug.assert(m == metal_units.primaryMode(.qs_mlx_nax_gemm_splitk));
    std.debug.assert(m == metal_units.primaryMode(.qs_mlx_nax_gemm_fused));
    std.debug.assert(m == metal_units.primaryMode(.qs_mlx_nax_splitk_accum));
    break :blk m;
};

/// Site 4 (#520 MM-2b): compiles all 4 `qs_mlx_nax_gemm_*` / `splitk_accum` units in their
/// declared `primaryMode` (`.precise`, M5 Max ABBA: thin 1.010x, splitk 1.009x, fused 0.988x,
/// 0 diffs) for native callers and `.mlx_stock` for `mlx_abi`.
pub fn bundle(src: []const u8, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) KernelBundle {
    _ = order;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = src,
        .math_mode = types.resolvePrimaryMode(caller, PRIMARY_MODE),
    };
}

fn getPsoFrom(dev: Device, cache: *PipelineCache, src: []const u8, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, bundle(src, fn_name_z, order, caller));
}

pub fn getThinPsoForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder) Error!Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getThinPsoForTest is test-only");
    return getPsoFrom(dev, cache, THIN_SOURCE, fn_name_z, order, .native);
}

/// Port of MLX `get_block_dims_common(dim0, dim1, 1, 10)` clamped to `max_threads`.
fn getBlockDims2d(dim0: u32, dim1: u32, max_threads: u32) [3]u32 {
    var bx: u32 = 1;
    var by: u32 = 1;
    const limit: u32 = @min(max_threads, 1024);
    while (true) {
        const prev = bx * by;
        if (dim0 >= bx * 2 and (bx * 2) * by <= limit) {
            bx *= 2;
        }
        if (dim1 >= by * 2 and bx * (by * 2) <= limit) {
            by *= 2;
        }
        if (bx * by == prev) break;
    }
    return .{ bx, by, 1 };
}

pub const THIN_KERNEL_NAMES = [_][:0]const u8{
    "qs_mlx_gemm_thin_nax_nn_sn1_bf16",
    "qs_mlx_gemm_thin_nax_nt_sn1_bf16",
    "qs_mlx_gemm_thin_nax_nn_sn2_bf16",
    "qs_mlx_gemm_thin_nax_nt_sn2_bf16",
    "qs_mlx_gemm_thin_nax_nn_sn1_ank_bf16",
    "qs_mlx_gemm_thin_nax_nt_sn1_ank_bf16",
    "qs_mlx_gemm_thin_nax_nn_sn2_ank_bf16",
    "qs_mlx_gemm_thin_nax_nt_sn2_ank_bf16",
};

pub const SPLITK_KERNEL_NAMES: [33][:0]const u8 = blk: {
    @setEvalBranchQuota(20000);
    var names: [33][:0]const u8 = undefined;
    var idx: usize = 0;
    for (std.enums.values(SplitkTileCfg)) |cfg| {
        for ([_]bool{ false, true }) |tb| {
            for ([_]bool{ false, true }) |am| {
                for ([_]bool{ false, true }) |an| {
                    names[idx] = comptimeSplitkSpec(cfg, tb, am, an).fn_name_z;
                    idx += 1;
                }
            }
        }
    }
    names[idx] = "qs_mlx_gemm_splitk_accum_bf16_f32";
    break :blk names;
};

pub const FUSED_KERNEL_NAMES: [40][:0]const u8 = blk: {
    @setEvalBranchQuota(20000);
    var names: [40][:0]const u8 = undefined;
    var idx: usize = 0;
    for (std.enums.values(FusedTileCfg)) |cfg| {
        for ([_]bool{ false, true }) |tb| {
            for ([_]bool{ false, true }) |am| {
                for ([_]bool{ false, true }) |an| {
                    names[idx] = comptimeFusedSpec(cfg, tb, am, an).fn_name_z;
                    idx += 1;
                }
            }
        }
    }
    break :blk names;
};

pub const THIN_AND_FUSED_KERNEL_NAMES: [THIN_KERNEL_NAMES.len + FUSED_KERNEL_NAMES.len][:0]const u8 =
    THIN_KERNEL_NAMES ++ FUSED_KERNEL_NAMES;

pub const Bf16GemmMlxNaxArg = enum(u8) {
    x = 0,
    w = 1,
    y = 2,
    scratch = 3,
};

pub const Bf16GemmMlxNaxRoute = enum(u8) {
    thin = 0,
    splitk = 1,
    fused = 2,
};

pub const Bf16GemmMlxNaxScalars = struct {
    transpose_b: bool,
    dev_info: device.DeviceInfo,
    route: Bf16GemmMlxNaxRoute,
};

pub const Bf16GemmMlxNaxDims = struct {
    M: u32,
    N: u32,
    K: u32,
    ldb: u32,
    part_size: u32,
    partitions: u32,
    expected_y: u32,
};

fn bf16GemmMlxNaxDims(
    facts: *const op_contract.Facts(Bf16GemmMlxNaxArg),
    s: Bf16GemmMlxNaxScalars,
) op_contract.Error!op_contract.Need(Bf16GemmMlxNaxArg, Bf16GemmMlxNaxDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w) orelse return error.InvalidShape;

    const w0 = try op_contract.checkedDimU32(wf.shape[0]);
    const w1 = try op_contract.checkedDimU32(wf.shape[1]);
    const N: u32 = if (s.transpose_b) w0 else w1;
    const K: u32 = if (s.transpose_b) w1 else w0;
    if (K == 0) return error.InvalidShape;
    if (xf.shape[xf.ndim - 1] != @as(i32, @intCast(K))) return error.InvalidShape;

    const total_x = try op_contract.checkedElemCount(xf);
    const total_w = try op_contract.checkedElemCount(wf);
    const m_u64 = total_x / @as(u64, K);
    if (m_u64 > std.math.maxInt(i32) or N > std.math.maxInt(i32) or K > std.math.maxInt(i32)) {
        return error.InvalidShape;
    }
    const M: u32 = @intCast(m_u64);
    const expected_y_u64 = try op_contract.checkedMulU64(M, N);
    const ldb: u32 = if (s.transpose_b) K else N;

    var part_size: u32 = 0;
    var partitions: u32 = 0;
    var expected_y_u32: u32 = 0;
    var needed_scratch: u64 = 0;

    if (s.route == .splitk and M > 0 and N > 0) {
        if (facts.get(.scratch) == null) return error.InvalidShape;
        if (expected_y_u64 > std.math.maxInt(i32)) return error.InvalidShape;
        expected_y_u32 = @intCast(expected_y_u64);
        const dev_class = detectDeviceClassFromInfo(s.dev_info);
        part_size = splitKPartitionSize(dev_class, M, N, K);
        partitions = ceilDiv(K, part_size);
        needed_scratch = try op_contract.checkedMulU64(partitions, expected_y_u64);
    }

    return .{
        .dims = .{
            .M = M,
            .N = N,
            .K = K,
            .ldb = ldb,
            .part_size = part_size,
            .partitions = partitions,
            .expected_y = expected_y_u32,
        },
        .elems = .init(.{
            .x = total_x,
            .w = total_w,
            .y = expected_y_u64,
            .scratch = needed_scratch,
        }),
    };
}

pub const bf16_gemm_mlx_nax_contract: op_contract.OpContract(
    Bf16GemmMlxNaxArg,
    Bf16GemmMlxNaxRoute,
    Bf16GemmMlxNaxScalars,
    Bf16GemmMlxNaxDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.range(2, op_contract.MAX_DIMS),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{
                .thin = .row_contiguous,
                .splitk = .row_contiguous,
                .fused = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .w = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16GemmMlxNaxArg.x),
            .layout = .init(.{
                .thin = .row_contiguous,
                .splitk = .row_contiguous,
                .fused = .row_contiguous,
            }),
            .extent = .exact,
            .in_place_with = null,
        },
        .y = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(Bf16GemmMlxNaxArg.x),
            .layout = .init(.{
                .thin = .row_contiguous,
                .splitk = .row_contiguous,
                .fused = .row_contiguous,
            }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .scratch = .{
            .role = .buffer_rw,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{
                .thin = .row_contiguous,
                .splitk = .row_contiguous,
                .fused = .row_contiguous,
            }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .thin = &THIN_KERNEL_NAMES,
        .splitk = &SPLITK_KERNEL_NAMES,
        .fused = &FUSED_KERNEL_NAMES,
    }),
    .dims = bf16GemmMlxNaxDims,
};

fn bf16GemmMlxNaxRoute(dev: Device, x: Tensor, w: Tensor, transpose_b: bool) Error!Bf16GemmMlxNaxRoute {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return Error.UnsupportedOperation;
    if (x.ndim < 2 or w.ndim != 2) return .fused;
    const wf = w.facts();
    const w0 = op_contract.checkedDimU32(wf.shape[0]) catch return .fused;
    const w1 = op_contract.checkedDimU32(wf.shape[1]) catch return .fused;
    const N: u32 = if (transpose_b) w0 else w1;
    const K: u32 = if (transpose_b) w1 else w0;
    if (K == 0 or N == 0) return .fused;
    const total_x = op_contract.checkedElemCount(x.facts()) catch return .fused;
    const m_u64 = total_x / @as(u64, K);
    if (m_u64 == 0 or m_u64 > std.math.maxInt(i32)) return .fused;
    return switch (selectKind(@intCast(m_u64), N, K, transpose_b)) {
        .thin => .thin,
        .splitk => .splitk,
        .fused => .fused,
    };
}

fn dispatchBf16GemmMlxNaxThin(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    transpose_b: bool,
    v: op_contract.Validated(Bf16GemmMlxNaxRoute, Bf16GemmMlxNaxDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;

    const sn: u32 = if (M < 2048) 1 else 2;
    const ks: u32 = 4 / sn;
    const aligned_nk = (M >= 32) and ((N % (32 * sn)) == 0) and ((K % (64 * ks)) == 0);
    const fn_name: [:0]const u8 = if (aligned_nk)
        (if (sn == 1)
            (if (transpose_b) "qs_mlx_gemm_thin_nax_nt_sn1_ank_bf16" else "qs_mlx_gemm_thin_nax_nn_sn1_ank_bf16")
        else
            (if (transpose_b) "qs_mlx_gemm_thin_nax_nt_sn2_ank_bf16" else "qs_mlx_gemm_thin_nax_nn_sn2_ank_bf16"))
    else if (sn == 1)
        (if (transpose_b) "qs_mlx_gemm_thin_nax_nt_sn1_bf16" else "qs_mlx_gemm_thin_nax_nn_sn1_bf16")
    else
        (if (transpose_b) "qs_mlx_gemm_thin_nax_nt_sn2_bf16" else "qs_mlx_gemm_thin_nax_nn_sn2_bf16");

    const pso = try getPsoFrom(dev, cache, THIN_SOURCE, fn_name, order, caller);
    const tm = ceilDiv(M, 32);
    const tn = ceilDiv(N, 32 * sn);
    const k_iters = ceilDiv(ceilDiv(K, 64), ks);
    const grid_x = std.math.mul(u32, tm, tn) catch return Error.InvalidShape;

    const params: QsMlxGemmParams = .{
        .M = @intCast(M),
        .N = @intCast(N),
        .K = @intCast(K),
        .lda = @intCast(K),
        .ldb = @intCast(v.dims.ldb),
        .ldd = @intCast(N),
        .tiles_n = @intCast(tn),
        .tiles_m = @intCast(tm),
        .swizzle_log = 0,
        .gemm_k_iterations_aligned = @intCast(k_iters),
    };

    const t = v.ticket();
    try enc.bindPipeline(t, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensor(y, 2);
    try enc.setValue(QsMlxGemmParams, &params, 3);
    try enc.launchThreadgroups(t, .{ grid_x, 1, 1 }, .{ 32 * sn * ks, 1, 1 });
}

fn dispatchBf16GemmMlxNaxSplitKWithTile(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    scratch: Tensor,
    transpose_b: bool,
    v: op_contract.Validated(Bf16GemmMlxNaxRoute, Bf16GemmMlxNaxDims),
    order: MathOrder,
    caller: MathCaller,
    tile_override: ?SplitkTileCfg,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;

    const dev_class = detectDeviceClass(dev);
    const part_size = v.dims.part_size;
    const partitions = v.dims.partitions;
    const expected_y = v.dims.expected_y;

    const tile_info = if (tile_override) |cfg| splitkTileInfo(cfg) else selectSplitkTile(dev_class, M, N, K);
    const bm = tile_info.bm;
    const bn = tile_info.bn;
    const bk = tile_info.bk;
    const wm = tile_info.wm;
    const wn = tile_info.wn;

    const tn = ceilDiv(N, bn);
    const tm = ceilDiv(M, bm);
    const swizzle_log: u32 = if (dev_class == .ultra)
        (if (M > N) 0 else 1)
    else
        (if (tm <= 3) 0 else 1);

    const tile: u32 = @as(u32, 1) << @intCast(swizzle_log);
    const tm_swizzled = ceilDiv(tm, tile);
    const tn_swizzled = std.math.mul(u32, tn, tile) catch return Error.InvalidShape;
    const tiles_per_part = std.math.mul(u32, tn_swizzled, tm_swizzled) catch return Error.InvalidShape;
    const grid_x = std.math.mul(u32, tiles_per_part, partitions) catch return Error.InvalidShape;

    const split_params: QsMlxSplitKParams = .{
        .M = @intCast(M),
        .N = @intCast(N),
        .K = @intCast(K),
        .lda = @intCast(K),
        .ldb = @intCast(v.dims.ldb),
        .ldc = @intCast(N),
        .tiles_n = @intCast(tn),
        .tiles_m = @intCast(tm),
        .split_k_partitions = @intCast(partitions),
        .split_k_partition_stride = @intCast(expected_y),
        .split_k_partition_size = @intCast(part_size),
        .swizzle_log = @intCast(swizzle_log),
        .gemm_k_iterations_aligned = @intCast(part_size / bk),
    };

    const split_spec = selectSplitkSpec(tile_info.cfg, transpose_b, (M % bm) == 0, (N % bn) == 0);
    const split_pso = try getPsoFrom(dev, cache, split_spec.source, split_spec.fn_name_z, order, caller);
    const t = v.ticket();

    try enc.bindPipeline(t, split_pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensor(scratch, 2);
    try enc.setValue(QsMlxSplitKParams, &split_params, 3);
    try enc.launchThreadgroups(t, .{ grid_x, 1, 1 }, .{ 32, wn, wm });

    // Enforce RAW visibility of `scratch` on live concurrent encoders; during ReplayGraph
    // capture (`enc.recorder != null`), `replay.zig` tracks the buffer-level RAW edge
    // (pass 1 writes `scratch`, pass 2 reads `scratch`) without injecting a global fence.
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    const accum_pso = try getPsoFrom(dev, cache, SPLITK_ACCUM_SOURCE, "qs_mlx_gemm_splitk_accum_bf16_f32", order, caller);
    const accum_params: QsMlxSplitKAccumParams = .{
        .k_partitions = @intCast(partitions),
        .partition_stride = @intCast(expected_y),
        .ldd = @intCast(N),
        .M = @intCast(M),
    };
    const tg = getBlockDims2d(N, M, accum_pso.max_tg_threads);

    try enc.bindPipeline(t, accum_pso);
    try enc.setTensorReadOnly(scratch, 0);
    try enc.setTensor(y, 1);
    try enc.setValue(QsMlxSplitKAccumParams, &accum_params, 2);
    try enc.launchThreads(t, .{ N, M, 1 }, tg);
}

fn dispatchBf16GemmMlxNaxFused(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    transpose_b: bool,
    v: op_contract.Validated(Bf16GemmMlxNaxRoute, Bf16GemmMlxNaxDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    if (v.dims.M == 0 or v.dims.N == 0) return;
    try dispatchFusedCore(
        Bf16GemmMlxNaxRoute,
        Bf16GemmMlxNaxDims,
        dev,
        cache,
        enc,
        x,
        w,
        y,
        1,
        v.dims.M,
        v.dims.N,
        v.dims.K,
        @intCast(v.dims.K),
        @intCast(v.dims.ldb),
        @intCast(v.dims.N),
        0,
        0,
        0,
        transpose_b,
        v,
        order,
        caller,
    );
}

/// Exact MLX NAX BF16 GEMM (`M > 1`, `MathOrder.mlx` 0-ULP bit-exact with Stock MLX `matmul.cpp`).
///
/// - When `transpose_b == false` (NN): `x` is `[..., M, K]`, `w` is `[K, N]`, `y` is `[..., M, N]`.
/// - When `transpose_b == true`  (NT): `x` is `[..., M, K]`, `w` is `[N, K]`, `y` is `[..., M, N]`.
/// - When `selectKind(M, N, K, transpose_b) == .splitk`, `scratch_opt` MUST be a `.float32` tensor
///   with at least `splitKScratchElems(M, N, K)` elements (`SlabPool` allocation); otherwise ignored.
pub fn bf16GemmMlxNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
    transpose_b: bool,
    order: MathOrder,
) Error!void {
    return bf16GemmMlxNaxWithCaller(dev, cache, enc, x, w, y, scratch_opt, transpose_b, order, .native);
}

pub fn bf16GemmMlxNaxWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
    transpose_b: bool,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try bf16GemmMlxNaxRoute(dev, x, w, transpose_b);
    const facts: op_contract.Facts(Bf16GemmMlxNaxArg) = .init(.{
        .x = x.facts(),
        .w = w.facts(),
        .y = y.facts(),
        .scratch = if (r == .splitk) (if (scratch_opt) |sc| sc.facts() else null) else null,
    });
    const scalars: Bf16GemmMlxNaxScalars = .{
        .transpose_b = transpose_b,
        .dev_info = dev.info,
        .route = r,
    };
    const v = try op_contract.validate(&bf16_gemm_mlx_nax_contract, r, &facts, scalars);
    switch (v.route) {
        .thin => try dispatchBf16GemmMlxNaxThin(dev, cache, enc, x, w, y, transpose_b, v, order, caller),
        .splitk => try dispatchBf16GemmMlxNaxSplitKWithTile(dev, cache, enc, x, w, y, scratch_opt.?, transpose_b, v, order, caller, null),
        .fused => try dispatchBf16GemmMlxNaxFused(dev, cache, enc, x, w, y, transpose_b, v, order, caller),
    }
}

pub fn dispatchFusedTileForTest(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    transpose_b: bool,
    cfg: FusedTileCfg,
    order: MathOrder,
) Error!void {
    if (comptime !@import("builtin").is_test) @compileError("dispatchFusedTileForTest is test-only");
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return Error.UnsupportedOperation;
    const facts: op_contract.Facts(Bf16GemmMlxNaxArg) = .init(.{
        .x = x.facts(),
        .w = w.facts(),
        .y = y.facts(),
        .scratch = null,
    });
    const scalars: Bf16GemmMlxNaxScalars = .{
        .transpose_b = transpose_b,
        .dev_info = dev.info,
        .route = .fused,
    };
    const v = try op_contract.validate(&bf16_gemm_mlx_nax_contract, .fused, &facts, scalars);
    if (v.dims.M == 0 or v.dims.N == 0) return;
    try dispatchFusedCoreWithTile(
        Bf16GemmMlxNaxRoute,
        Bf16GemmMlxNaxDims,
        dev,
        cache,
        enc,
        x,
        w,
        y,
        1,
        v.dims.M,
        v.dims.N,
        v.dims.K,
        @intCast(v.dims.K),
        @intCast(v.dims.ldb),
        @intCast(v.dims.N),
        0,
        0,
        0,
        transpose_b,
        v,
        order,
        .native,
        cfg,
    );
}

pub fn dispatchSplitkTileForTest(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w: Tensor,
    y: Tensor,
    scratch: Tensor,
    transpose_b: bool,
    cfg: SplitkTileCfg,
    order: MathOrder,
) Error!void {
    if (comptime !@import("builtin").is_test) @compileError("dispatchSplitkTileForTest is test-only");
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return Error.UnsupportedOperation;
    const facts: op_contract.Facts(Bf16GemmMlxNaxArg) = .init(.{
        .x = x.facts(),
        .w = w.facts(),
        .y = y.facts(),
        .scratch = scratch.facts(),
    });
    const scalars: Bf16GemmMlxNaxScalars = .{
        .transpose_b = transpose_b,
        .dev_info = dev.info,
        .route = .splitk,
    };
    const v = try op_contract.validate(&bf16_gemm_mlx_nax_contract, .splitk, &facts, scalars);
    try dispatchBf16GemmMlxNaxSplitKWithTile(dev, cache, enc, x, w, y, scratch, transpose_b, v, order, .native, cfg);
}

fn dispatchFusedCore(
    comptime Route: type,
    comptime Dims: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    d_batch_stride: i64,
    transpose_b: bool,
    v: op_contract.Validated(Route, Dims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    return dispatchFusedCoreWithTile(
        Route,
        Dims,
        dev,
        cache,
        enc,
        a,
        b,
        out,
        batch,
        M,
        N,
        K,
        lda,
        ldb,
        ldd,
        a_batch_stride,
        b_batch_stride,
        d_batch_stride,
        transpose_b,
        v,
        order,
        caller,
        null,
    );
}

fn dispatchFusedCoreWithTile(
    comptime Route: type,
    comptime Dims: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    d_batch_stride: i64,
    transpose_b: bool,
    v: op_contract.Validated(Route, Dims),
    order: MathOrder,
    caller: MathCaller,
    tile_override: ?FusedTileCfg,
) Error!void {
    const dev_class = detectDeviceClass(dev);
    const tile_info = if (tile_override) |cfg| fusedTileInfo(cfg) else selectFusedTile(dev_class, M, N, K);
    const bm = tile_info.bm;
    const bn = tile_info.bn;
    const bk = tile_info.bk;
    const wm = tile_info.wm;
    const wn = tile_info.wn;
    const cfg = tile_info.cfg;

    const tn = ceilDiv(N, bn);
    const tm = ceilDiv(M, bm);
    const swizzle_log: u32 = if (tm <= 1) 0 else switch (dev_class) {
        .max_or_pro => 2,
        .ultra => if (M > N) 0 else 2,
        .base => if (tm <= 3) 0 else 1,
    };

    const tile: u32 = @as(u32, 1) << @intCast(swizzle_log);
    const grid_x = std.math.mul(u32, tn, tile) catch return Error.InvalidShape;
    const grid_y = ceilDiv(tm, tile);

    const params: QsMlxGemmParams = .{
        .M = @intCast(M),
        .N = @intCast(N),
        .K = @intCast(K),
        .lda = lda,
        .ldb = ldb,
        .ldd = ldd,
        .tiles_n = @intCast(tn),
        .tiles_m = @intCast(tm),
        .batch_stride_a = a_batch_stride,
        .batch_stride_b = b_batch_stride,
        .batch_stride_d = d_batch_stride,
        .swizzle_log = @intCast(swizzle_log),
        .gemm_k_iterations_aligned = @intCast(K / bk),
        .batch_ndim = if (batch > 1) 1 else 0,
    };

    const spec = selectFusedSpec(cfg, transpose_b, (M % bm) == 0, (N % bn) == 0);
    const pso = try getPsoFrom(dev, cache, spec.source, spec.fn_name_z, order, caller);
    const t = v.ticket();
    try enc.bindPipeline(t, pso);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensor(out, 2);
    try enc.setValue(QsMlxGemmParams, &params, 3);
    try enc.launchThreadgroups(t, .{ grid_x, grid_y, batch }, .{ 32, wn, wm });
}

pub const MatmulFusedBatchedArg = enum(u8) {
    a = 0,
    b = 1,
    out = 2,
};

pub const MatmulFusedBatchedRoute = enum(u8) {
    metal_nax = 0,
};

pub const MatmulFusedBatchedScalars = struct {
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    d_batch_stride: i64,
    transpose_b: bool,
};

pub const MatmulFusedBatchedDims = struct {
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    lda: i32,
    ldb: i32,
    ldd: i32,
};

fn matmulFusedBatchedDims(
    facts: *const op_contract.Facts(MatmulFusedBatchedArg),
    s: MatmulFusedBatchedScalars,
) op_contract.Error!op_contract.Need(MatmulFusedBatchedArg, MatmulFusedBatchedDims) {
    const af = facts.get(.a) orelse return error.InvalidShape;
    const bf = facts.get(.b) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    if (s.K == 0 or s.lda <= 0 or s.ldb <= 0 or s.ldd <= 0) return error.InvalidShape;
    if (s.M > std.math.maxInt(i32) or s.N > std.math.maxInt(i32) or s.K > std.math.maxInt(i32)) {
        return error.InvalidShape;
    }
    if (s.batch == 0 or s.M == 0 or s.N == 0) {
        return .{
            .dims = .{ .batch = s.batch, .M = s.M, .N = s.N, .K = s.K, .lda = s.lda, .ldb = s.ldb, .ldd = s.ldd },
            .elems = .init(.{ .a = 0, .b = 0, .out = 0 }),
        };
    }

    const lda_u: u32 = @intCast(s.lda);
    const ldb_u: u32 = @intCast(s.ldb);
    const ldd_u: u32 = @intCast(s.ldd);
    const b_rows: u32 = if (s.transpose_b) s.N else s.K;
    const b_cols: u32 = if (s.transpose_b) s.K else s.N;

    if (s.M > 1 and lda_u < s.K) return error.InvalidShape;
    if (b_rows > 1 and ldb_u < b_cols) return error.InvalidShape;
    if (s.M > 1 and ldd_u < s.N) return error.InvalidShape;

    try op_contract.checkStridedAccess(af, s.batch, s.M, s.K, lda_u, s.a_batch_stride);
    try op_contract.checkStridedAccess(bf, s.batch, b_rows, b_cols, ldb_u, s.b_batch_stride);
    try op_contract.checkStridedAccess(of, s.batch, s.M, s.N, ldd_u, s.d_batch_stride);

    return .{
        .dims = .{
            .batch = s.batch,
            .M = s.M,
            .N = s.N,
            .K = s.K,
            .lda = s.lda,
            .ldb = s.ldb,
            .ldd = s.ldd,
        },
        .elems = .init(.{
            .a = try op_contract.checkedMulU64(s.M, s.K),
            .b = try op_contract.checkedMulU64(b_rows, b_cols),
            .out = try op_contract.checkedMulU64(s.M, s.N),
        }),
    };
}

pub const matmul_fused_batched_contract: op_contract.OpContract(
    MatmulFusedBatchedArg,
    MatmulFusedBatchedRoute,
    MatmulFusedBatchedScalars,
    MatmulFusedBatchedDims,
) = .{
    .args = .init(.{
        .a = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_nax = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .b = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(MatmulFusedBatchedArg.a),
            .layout = .init(.{ .metal_nax = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(MatmulFusedBatchedArg.a),
            .layout = .init(.{ .metal_nax = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_nax = &FUSED_KERNEL_NAMES,
    }),
    .dims = matmulFusedBatchedDims,
};

fn matmulFusedBatchedRoute(dev: Device) Error!MatmulFusedBatchedRoute {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return Error.UnsupportedOperation;
    return .metal_nax;
}

fn dispatchMatmulFusedBatched(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    a_batch_stride: i64,
    b_batch_stride: i64,
    d_batch_stride: i64,
    transpose_b: bool,
    v: op_contract.Validated(MatmulFusedBatchedRoute, MatmulFusedBatchedDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    if (v.dims.batch == 0 or v.dims.M == 0 or v.dims.N == 0) return;
    try dispatchFusedCore(
        MatmulFusedBatchedRoute,
        MatmulFusedBatchedDims,
        dev,
        cache,
        enc,
        a,
        b,
        out,
        v.dims.batch,
        v.dims.M,
        v.dims.N,
        v.dims.K,
        v.dims.lda,
        v.dims.ldb,
        v.dims.ldd,
        a_batch_stride,
        b_batch_stride,
        d_batch_stride,
        transpose_b,
        v,
        order,
        caller,
    );
}

/// Exact MLX batched NAX BF16 GEMM (`steel_matmul_regular_axpby_nax` with `grid.z = batch`).
/// Supports strided 3D/batched BF16 matmuls (`batch >= 1, M >= 1, N >= 1, K >= 1`, `transpose_a == false`)
/// with 0-ULP bit-exact `MathOrder.mlx` accumulation order.
pub fn matmulFusedBatched(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    d_batch_stride: i64,
    transpose_b: bool,
    order: MathOrder,
) Error!void {
    return matmulFusedBatchedWithCaller(dev, cache, enc, a, b, out, batch, M, N, K, lda, ldb, ldd, a_batch_stride, b_batch_stride, d_batch_stride, transpose_b, order, .native);
}

fn matmulFusedBatchedWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    a: Tensor,
    b: Tensor,
    out: Tensor,
    batch: u32,
    M: u32,
    N: u32,
    K: u32,
    lda: i32,
    ldb: i32,
    ldd: i32,
    a_batch_stride: i64,
    b_batch_stride: i64,
    d_batch_stride: i64,
    transpose_b: bool,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try matmulFusedBatchedRoute(dev);
    const facts: op_contract.Facts(MatmulFusedBatchedArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out = out.facts(),
    });
    const scalars: MatmulFusedBatchedScalars = .{
        .batch = batch,
        .M = M,
        .N = N,
        .K = K,
        .lda = lda,
        .ldb = ldb,
        .ldd = ldd,
        .a_batch_stride = a_batch_stride,
        .b_batch_stride = b_batch_stride,
        .d_batch_stride = d_batch_stride,
        .transpose_b = transpose_b,
    };
    const v = try op_contract.validate(&matmul_fused_batched_contract, r, &facts, scalars);
    switch (v.route) {
        .metal_nax => try dispatchMatmulFusedBatched(
            dev,
            cache,
            enc,
            a,
            b,
            out,
            a_batch_stride,
            b_batch_stride,
            d_batch_stride,
            transpose_b,
            v,
            order,
            caller,
        ),
    }
}

/// `mlx_*` C-ABI entrypoints selecting `.mlx_stock` via `MathCaller.mlx_abi` (`#562` D1 / `#919`).
pub const mlx_abi = struct {
    pub fn bf16GemmMlxNax(dev: Device, cache: *PipelineCache, enc: *Encoder, x: Tensor, w: Tensor, y: Tensor, scratch_opt: ?Tensor, transpose_b: bool, order: MathOrder) Error!void {
        return bf16GemmMlxNaxWithCaller(dev, cache, enc, x, w, y, scratch_opt, transpose_b, order, .mlx_abi);
    }
    pub fn matmulFusedBatched(dev: Device, cache: *PipelineCache, enc: *Encoder, a: Tensor, b: Tensor, out: Tensor, batch: u32, M: u32, N: u32, K: u32, lda: i32, ldb: i32, ldd: i32, a_batch_stride: i64, b_batch_stride: i64, d_batch_stride: i64, transpose_b: bool, order: MathOrder) Error!void {
        return matmulFusedBatchedWithCaller(dev, cache, enc, a, b, out, batch, M, N, K, lda, ldb, ldd, a_batch_stride, b_batch_stride, d_batch_stride, transpose_b, order, .mlx_abi);
    }
};

test "selectKind matches MLX matmul.cpp NAX dispatch thresholds" {
    // GDN in_proj_a/b: [M, 2048] @ [2048, 32] -> thin (both NN and NT)
    try std.testing.expectEqual(DispatchKind.thin, selectKind(16, 32, 2048, false));
    try std.testing.expectEqual(DispatchKind.thin, selectKind(4096, 32, 2048, false));
    try std.testing.expectEqual(DispatchKind.thin, selectKind(16, 32, 2048, true));

    // shared_expert_gate (N=1) and HC projections (N=4, 24) -> thin
    try std.testing.expectEqual(DispatchKind.thin, selectKind(64, 1, 2048, false));
    try std.testing.expectEqual(DispatchKind.thin, selectKind(64, 24, 2048, false));

    // MoE router NN: [M, 2048] @ [2048, 256]
    try std.testing.expectEqual(DispatchKind.splitk, selectKind(4, 256, 2048, false));
    try std.testing.expectEqual(DispatchKind.splitk, selectKind(64, 256, 2048, false));
    try std.testing.expectEqual(DispatchKind.splitk, selectKind(1023, 256, 2048, false));
    try std.testing.expectEqual(DispatchKind.fused, selectKind(1024, 256, 2048, false));
    try std.testing.expectEqual(DispatchKind.fused, selectKind(17724, 256, 2048, false));

    // MoE router NT: M <= 64 -> thin, 65..1023 -> splitk, >= 1024 -> fused
    try std.testing.expectEqual(DispatchKind.thin, selectKind(64, 256, 2048, true));
    try std.testing.expectEqual(DispatchKind.splitk, selectKind(65, 256, 2048, true));
    try std.testing.expectEqual(DispatchKind.fused, selectKind(1024, 256, 2048, true));

    // lm_head NT: [M, 2048] @ [248320, 2048]^T
    try std.testing.expectEqual(DispatchKind.thin, selectKind(32, 248320, 2048, true));
    try std.testing.expectEqual(DispatchKind.fused, selectKind(128, 248320, 2048, true));
}

test "splitKPartitionSize and splitKScratchElems match MLX" {
    try std.testing.expectEqual(@as(u32, 512), splitKPartitionSize(.ultra, 16, 256, 1024));
    try std.testing.expectEqual(@as(u32, 1024), splitKPartitionSize(.ultra, 16, 256, 2048));
    try std.testing.expectEqual(@as(u32, 2048), splitKPartitionSize(.ultra, 16, 256, 4096));
    try std.testing.expectEqual(@as(u32, 2048), splitKPartitionSize(.ultra, 512, 512, 8192));
    try std.testing.expectEqual(@as(u32, 4096), splitKPartitionSize(.ultra, 2500, 512, 8192));
    try std.testing.expectEqual(@as(u32, 4096), splitKPartitionSize(.max_or_pro, 512, 512, 8192));

    // MoE router M=16, N=256, K=2048 -> 2 partitions * 16 * 256 = 8192 f32 elems
    try std.testing.expectEqual(@as(usize, 2 * 16 * 256), splitKScratchElems(16, 256, 2048));
    try std.testing.expectEqual(@as(usize, 0), splitKScratchElems(16, 32, 2048));
    try std.testing.expectEqual(@as(usize, 0), splitKScratchElems(17724, 256, 2048));
    try std.testing.expectEqual(@as(usize, 0), splitKScratchElemsFor(16, 256, 2048, true));
    try std.testing.expectEqual(@as(usize, 2 * 16 * 256), splitKScratchElemsFor(16, 256, 2048, false));
}

test "getBlockDims2d matches MLX get_block_dims_common" {
    try std.testing.expectEqual([3]u32{ 32, 32, 1 }, getBlockDims2d(256, 256, 1024));
    try std.testing.expectEqual([3]u32{ 256, 4, 1 }, getBlockDims2d(256, 4, 1024));
    try std.testing.expectEqual([3]u32{ 64, 16, 1 }, getBlockDims2d(256, 16, 1024));
}

test "selectSplitkTile and selectFusedTile match MLX matmul.cpp across SKUs" {
    // Ultra large-K splitk: (M > 2048 || N > 2048) && K > 4096
    const sk_u_mn = selectSplitkTile(.ultra, 2500, 1024, 8192);
    try std.testing.expectEqual(SplitkTileCfg.bm64_bn128_bk512, sk_u_mn.cfg);
    const sk_u_nm = selectSplitkTile(.ultra, 1024, 2500, 8192);
    try std.testing.expectEqual(SplitkTileCfg.bm128_bn64_bk512, sk_u_nm.cfg);
    const sk_u_small = selectSplitkTile(.ultra, 2048, 2048, 8192);
    try std.testing.expectEqual(SplitkTileCfg.bm64_bn64_bk256, sk_u_small.cfg);
    // Non-Ultra large-K splitk: 128x128x512
    const sk_mp = selectSplitkTile(.max_or_pro, 1024, 1024, 8192);
    try std.testing.expectEqual(SplitkTileCfg.bm128_bn128_bk512, sk_mp.cfg);

    // Fused: Base uses 128x128x512 (wm=4, wn=4)
    const f_base = selectFusedTile(.base, 512, 1024, 2048);
    try std.testing.expectEqual(FusedTileCfg.bm128_bn128_bk512, f_base.cfg);
    // Fused: Max/Pro uses bk=64 when K >= 8192 && K > M + N, else bk=256
    const f_mp64 = selectFusedTile(.max_or_pro, 1024, 1024, 8192);
    try std.testing.expectEqual(FusedTileCfg.bm64_bn128_bk64, f_mp64.cfg);
    const f_mp256 = selectFusedTile(.max_or_pro, 4096, 4096, 8192);
    try std.testing.expectEqual(FusedTileCfg.bm64_bn128_bk256, f_mp256.cfg);
}

test "mlx_nax_gemm: single-owner tile tables derive exact kernel names and template args" {
    inline for (std.meta.tags(SplitkTileCfg)) |cfg| {
        const info = splitkTileInfo(cfg);
        try std.testing.expectEqual(cfg, info.cfg);
        const spec = selectSplitkSpec(cfg, true, true, false);
        var name_buf: [128]u8 = undefined;
        const expected_name = try std.fmt.bufPrint(
            &name_buf,
            "qs_mlx_gemm_splitk_nax_nt_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_am1_an0_bf16",
            .{ info.bm, info.bn, info.bk, info.wm, info.wn },
        );
        try std.testing.expectEqualStrings(expected_name, spec.fn_name_z);
        var args_buf: [160]u8 = undefined;
        const expected_args = try std.fmt.bufPrint(
            &args_buf,
            "qs_mlx_gemm_splitk_nax_impl, bfloat, {d}, {d}, {d}, {d}, {d}, false, true, true, false, float)",
            .{ info.bm, info.bn, info.bk, info.wm, info.wn },
        );
        try std.testing.expect(std.mem.indexOf(u8, spec.source, expected_args) != null);
    }

    inline for (std.meta.tags(FusedTileCfg)) |cfg| {
        const info = fusedTileInfo(cfg);
        try std.testing.expectEqual(cfg, info.cfg);
        const spec = selectFusedSpec(cfg, false, false, true);
        var name_buf: [128]u8 = undefined;
        const expected_name = try std.fmt.bufPrint(
            &name_buf,
            "qs_mlx_gemm_fused_nax_nn_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_am0_an1_bf16",
            .{ info.bm, info.bn, info.bk, info.wm, info.wn },
        );
        try std.testing.expectEqualStrings(expected_name, spec.fn_name_z);
        var args_buf: [160]u8 = undefined;
        const expected_args = try std.fmt.bufPrint(
            &args_buf,
            "qs_mlx_gemm_fused_nax_impl, bfloat, {d}, {d}, {d}, {d}, {d}, false, false, false, true, float)",
            .{ info.bm, info.bn, info.bk, info.wm, info.wn },
        );
        try std.testing.expect(std.mem.indexOf(u8, spec.source, expected_args) != null);
    }
}
