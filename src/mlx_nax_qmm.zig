//! Exact MLX NAX Q4-G64 & Q2-G64 Quantized Matmul Dispatch for Quicksilver
//! (`MathOrder.mlx` 0-ULP bit-exact parity with Apple MLX `quantized.cpp`).
//!
//! Ports Apple MLX `dispatch_qmm_t` (`quantized.cpp:2366-2448`) for non-batched
//! transposed affine quantized matmuls (`group_size = 64`, `bits in {2, 4}`, `bfloat16`):
//!   - `qmm_int_nax`: `affine_quantize_rows` + `affine_qmm_t_int_nax[_splitk]` (Q4, M >= 32, 2*tiles >= 3*cores)
//!   - `qmm_splitk_nax`: staged `affine_qmm_t_nax_splitk` (BM=64, BN=64, BK=64, WM=4, WN=1) + `splitk_accum`
//!   - `qmm_nax`: staged `affine_qmm_t_nax` (or TGP `WM=2, WN=2` fallback when `N % 64 != 0` or unaligned `x`)
//!   - `qmv_wide_vec`: vectorized `uint32_t` / `uint16_t` + `uint4` exact MLX `affine_qmv_wide`
//!   - `qmv_fast`: exact MLX `affine_qmv_fast` for `Q2-G64 M=1`
//!
//! Pipeline math mode is owned by `math_mode.resolvePrimaryMode` (`SOURCE` -> `.precise`,
//! `NAX_OPS_SOURCE` -> `.mlx_safe`, `#520` MM-2b; `.mlx_abi` compiles `.mlx_stock`).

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

pub const SOURCE: []const u8 = metal_units.get(.qs_mlx_nax_qmm).source;
const NAX_OPS_SOURCE: []const u8 = metal_units.get(.qs_nax_ops).source;

pub const DeviceClass = enum {
    ultra,
    max,
    pro,
    base,
};

pub const DispatchPlan = enum {
    qmv_quad,
    qmv_general,
    qmv_fast,
    qmv_wide,
    qmv_nax,
    qmm_int_nax,
    qmm_splitk_nax,
    qmm_nax_staged,
    qmm_nax_tgp,
};

pub const DispatchPlanDetails = struct {
    plan: DispatchPlan,
    split_k: u32 = 1,
    copy_x: bool = false,
};

const QsMlxQmmParams = extern struct {
    K: i32,
    N: i32,
    M: i32,
    k_partition_size: i32 = 0,
    split_k_partition_stride: i64 = 0,
    swizzle_log: i32 = 0,
    tiles_n: i32 = 0,
};

/// Explicit activation and tile dispatch mode for `q4G64Mlx`.
/// - `.bf16`: default production mode; never selects `qmm_int_nax`.
/// - `.int8_auto` / `.int8_bm64` / `.int8_bm128`: explicit opt-in to `qmm_int_nax` (test-only).
pub const QmmDispatchMode = enum {
    bf16,
    int8_auto,
    int8_bm64,
    int8_bm128,

    pub fn int8Enabled(self: QmmDispatchMode) bool {
        return self != .bf16;
    }
};

/// Single owner of the default Q4-G64 activation dispatch mode (governing both dispatch and
/// scratch sizing across `mlx_nax_qmm.zig` and `ops.zig`).
/// Disabled by default (no environment knob) to match the FP activation contract until
/// INT8 QMM numerical parity is proven.
pub const DEFAULT_DISPATCH_MODE: QmmDispatchMode = .bf16;

const QsMlxQmmSplitKAccumParams = extern struct {
    k_partitions: i32,
    ldd: i32,
    M: i32,
    _pad: i32 = 0,
    partition_stride: i64,
};

const QsMlxQuantizeRowsParams = extern struct {
    K: i32,
    M: i32,
};

const QsMlxQmvParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    vecs_per_tg: u32 = 0,
};

const QsMlxCopyParams = extern struct {
    count: u64,
};

comptime {
    if (@sizeOf(QsMlxQmmParams) != 32) @compileError("QsMlxQmmParams ABI size mismatch");
    if (@offsetOf(QsMlxQmmParams, "split_k_partition_stride") != 16) @compileError("QsMlxQmmParams alignment mismatch");
    if (@sizeOf(QsMlxQmmSplitKAccumParams) != 24) @compileError("QsMlxQmmSplitKAccumParams ABI size mismatch");
    if (@offsetOf(QsMlxQmmSplitKAccumParams, "partition_stride") != 16) @compileError("QsMlxQmmSplitKAccumParams alignment mismatch");
    if (@sizeOf(QsMlxQuantizeRowsParams) != 8) @compileError("QsMlxQuantizeRowsParams ABI size mismatch");
    if (@sizeOf(QsMlxQmvParams) != 16) @compileError("QsMlxQmvParams ABI size mismatch");
    if (@sizeOf(QsMlxCopyParams) != 8) @compileError("QsMlxCopyParams ABI size mismatch");
}

const ceilDiv = types.ceilDiv;

/// Classify Apple Silicon SKU via the single-owner `capability.skuTier` (`DeviceInfo.skuTier`).
pub fn detectDeviceClassFromInfo(info: device.DeviceInfo) DeviceClass {
    return switch (info.skuTier()) {
        .ultra => .ultra,
        .max => .max,
        .pro => .pro,
        .base => .base,
    };
}

pub fn detectDeviceClass(dev: Device) DeviceClass {
    return detectDeviceClassFromInfo(dev.info);
}

/// Core count of a full chip of this class, for a device that does not report its own.
pub fn gpuCoreCountForClass(dev_class: DeviceClass) u32 {
    return switch (dev_class) {
        .ultra => 80,
        .max => 40,
        .pro => 20,
        .base => 10,
    };
}

/// MLX `metal::gpu_core_count()`: what the GPU reports, so a binned chip splits K as stock does.
pub fn gpuCoreCountFromInfo(info: device.DeviceInfo) u32 {
    if (info.gpu_core_count != 0) return info.gpu_core_count;
    return gpuCoreCountForClass(detectDeviceClassFromInfo(info));
}

pub fn gpuCoreCount(dev: Device) u32 {
    return gpuCoreCountFromInfo(dev.info);
}

/// Exact port of MLX `get_qmv_batch_limit(D=K, O=N, d)` (`quantized.cpp:89-147`).
pub fn getQmvBatchLimitFor(dev_class: DeviceClass, supports_nax: bool, K: u32, N: u32) u32 {
    if (supports_nax and dev_class != .ultra) {
        if (K <= 2048 and N <= 2048) return 33;
        if (K <= 4096 and N <= 4096) return 25;
        return 13;
    }
    if (dev_class == .ultra) {
        if (K <= 2048 and N <= 2048) return 32;
        if (K <= 4096 and N <= 4096) return 18;
        return 12;
    }
    if (K <= 2048 and N <= 2048) return 13;
    if (K <= 4096 and N <= 4096) return 15;
    return 13;
}

/// Exact port of MLX `use_qmm_int_nax` (`quantized.cpp:1094-1110`) for `group_size=64, bf16`.
pub fn useQmmIntNaxFor(
    supports_nax: bool,
    cores: u32,
    x_offset: usize,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
) bool {
    if (!supports_nax) return false;
    if (bits != 4) return false;
    if ((K % 64) != 0 or (N % 64) != 0 or (x_offset % 16) != 0) return false;
    const tiles: u64 = (@as(u64, N) / 64) * @as(u64, ceilDiv(M, 64));
    const eff_cores: u64 = if (cores > 0) cores else 16;
    return M >= 32 and 2 * tiles >= 3 * eff_cores;
}

/// Exact port of MLX `qmm_int_nax_k_partitions` (`quantized.cpp:1158-1169`) for `group_size=64`.
pub fn qmmIntNaxKPartitionsFor(cores: u32, M: u32, N: u32, K: u32) u32 {
    const tiles: u64 = (@as(u64, N) / 64) * @as(u64, ceilDiv(M, 64));
    const k_align: u32 = 64;
    const max_tgs: u64 = if (cores > 0) 4 * @as(u64, cores) else 64;
    var split_k: u32 = 1;
    while (split_k < 8 and
        tiles * @as(u64, split_k) * 2 <= max_tgs and
        (K % (split_k * 2 * k_align)) == 0 and
        (K / (split_k * 2)) >= 256)
    {
        split_k *= 2;
    }
    return split_k;
}

/// Exact port of MLX `use_qmm_nax_splitk` (`quantized.cpp:1525-1536`) for bf16.
pub fn useQmmNaxSplitKForGroup(supports_nax: bool, M: u32, N: u32, K: u32, group_size: u32) bool {
    if (!supports_nax or (N % 64) != 0 or (K % 64) != 0 or (K % group_size) != 0) return false;
    const bm: u32 = if (M <= 32) 32 else 64;
    const tiles: u64 = (@as(u64, N) / 64) * @as(u64, ceilDiv(M, bm));
    return (tiles * 2 <= 256) and ((K % (2 * @max(64, group_size))) == 0);
}

pub fn useQmmNaxSplitKFor(supports_nax: bool, M: u32, N: u32, K: u32) bool {
    return useQmmNaxSplitKForGroup(supports_nax, M, N, K, 64);
}

/// Exact port of MLX `qmm_nax_k_partitions` (`quantized.cpp:1539-1555`).
pub fn qmmNaxKPartitionsForGroup(cores: u32, M: u32, N: u32, K: u32, group_size: u32) u32 {
    const tiles: u64 = (@as(u64, N) / 64) * @as(u64, ceilDiv(M, 64));
    const k_align: u32 = @max(64, group_size);
    var max_tgs: u64 = 256;
    if (cores > 0) {
        max_tgs = @min(@as(u64, 256), (6 * @as(u64, cores) * @max(@as(u64, K), 2048)) / 2048);
    }
    var split_k: u32 = 1;
    while (split_k < 4 and
        tiles * @as(u64, split_k) * 2 <= max_tgs and
        (K % (split_k * 2 * k_align)) == 0 and
        (K / (split_k * 2)) >= 256)
    {
        split_k *= 2;
    }
    return split_k;
}

pub fn qmmNaxKPartitionsFor(cores: u32, M: u32, N: u32, K: u32) u32 {
    return qmmNaxKPartitionsForGroup(cores, M, N, K, 64);
}

/// Detailed dispatch planner for `bits in {2, 4}, gs=64` with explicit activation mode.
/// `qmm_int_nax` is selected ONLY when `mode.int8Enabled()` is true.
pub fn selectDispatchPlanDetailsWithMode(
    dev_class: DeviceClass,
    supports_nax: bool,
    cores: u32,
    x_offset: usize,
    w_offset: usize,
    s_offset: usize,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
    mode: QmmDispatchMode,
) DispatchPlanDetails {
    const vector_limit = getQmvBatchLimitFor(dev_class, supports_nax, K, N);

    // Branch 1: affine_qmv_nax (bits == 4, 4 <= M <= 16, N >= 512, K >= 1024, aligned)
    if (supports_nax and bits == 4 and M >= 4 and M <= 16 and
        N >= 512 and (N % 32) == 0 and K >= 1024 and (K % 128) == 0 and
        (x_offset % 16) == 0 and (w_offset % 16) == 0 and (s_offset % 2) == 0)
    {
        return .{ .plan = .qmv_nax };
    }

    // Branch 2: affine_qmm_t_int_nax (bits == 4, M >= 32, 2*tiles >= 3*cores) — opt-in only.
    if (mode.int8Enabled() and useQmmIntNaxFor(supports_nax, cores, x_offset, M, N, K, bits)) {
        return .{
            .plan = .qmm_int_nax,
            .split_k = qmmIntNaxKPartitionsFor(cores, M, N, K),
        };
    }

    // Branch 3: mid-row qmm_splitk_nax (8 <= M < vector_limit, M*N >= 16384)
    // Stock MLX copies `x` when `x.offset() % 8 != 0` so staged NAX always runs here.
    if (M >= 8 and M < vector_limit and @as(u64, M) * @as(u64, N) >= 16384 and
        useQmmNaxSplitKFor(supports_nax, M, N, K))
    {
        const sk = qmmNaxKPartitionsFor(cores, M, N, K);
        const copy_x = (x_offset & 7) != 0;
        return .{
            .plan = if (sk > 1) .qmm_splitk_nax else .qmm_nax_staged,
            .split_k = sk,
            .copy_x = copy_x,
        };
    }

    // Branch 4: M >= vector_limit (matrix-matrix product)
    if (M >= vector_limit) {
        if (useQmmNaxSplitKFor(supports_nax, M, N, K)) {
            const sk = qmmNaxKPartitionsFor(cores, M, N, K);
            const copy_x = (x_offset & 7) != 0;
            return .{
                .plan = if (sk > 1) .qmm_splitk_nax else .qmm_nax_staged,
                .split_k = sk,
                .copy_x = copy_x,
            };
        }
        if (supports_nax and (K % 64) == 0) {
            const staged_ok = ((N % 64) == 0) and ((x_offset & 7) == 0);
            return .{ .plan = if (staged_ok) .qmm_nax_staged else .qmm_nax_tgp };
        }
    }

    // Branch 5: dispatch_qmv (`quantized.cpp:2321-2363`)
    if (K == 64 or K == 128) return .{ .plan = .qmv_quad };
    if (M >= 2) return .{ .plan = .qmv_wide };
    if ((K % 512) == 0) return .{ .plan = .qmv_fast };
    return .{ .plan = .qmv_general };
}

/// Detailed dispatch planner for default dispatch (`DEFAULT_DISPATCH_MODE`).
pub fn selectDispatchPlanDetails(
    dev_class: DeviceClass,
    supports_nax: bool,
    cores: u32,
    x_offset: usize,
    w_offset: usize,
    s_offset: usize,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
) DispatchPlanDetails {
    return selectDispatchPlanDetailsWithMode(
        dev_class,
        supports_nax,
        cores,
        x_offset,
        w_offset,
        s_offset,
        M,
        N,
        K,
        bits,
        DEFAULT_DISPATCH_MODE,
    );
}

/// Pure dispatch planner matching MLX `dispatch_qmm_t` (`quantized.cpp:2366-2448`) for `bits in {2, 4}, gs=64`.
pub fn selectDispatchPlan(
    dev_class: DeviceClass,
    supports_nax: bool,
    cores: u32,
    x_offset: usize,
    w_offset: usize,
    s_offset: usize,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
) DispatchPlan {
    return selectDispatchPlanDetails(
        dev_class,
        supports_nax,
        cores,
        x_offset,
        w_offset,
        s_offset,
        M,
        N,
        K,
        bits,
    ).plan;
}

/// Pure scratch byte calculation (caller-allocated `SlabPool` / `Arena` tensor, 256B-aligned sub-slices)
/// for an explicit `QmmDispatchMode`. Returns `0` for single-stage kernels that require no scratch.
pub fn scratchBytesNeededForWithMode(
    dev_class: DeviceClass,
    supports_nax: bool,
    cores: u32,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
    x_byte_offset: usize,
    w_byte_offset: usize,
    s_byte_offset: usize,
    mode: QmmDispatchMode,
) usize {
    if (M == 0 or N == 0 or K == 0 or (bits != 2 and bits != 4)) return 0;
    const d = selectDispatchPlanDetailsWithMode(
        dev_class,
        supports_nax,
        cores,
        x_byte_offset,
        w_byte_offset,
        s_byte_offset,
        M,
        N,
        K,
        bits,
        mode,
    );
    const copy_x_bytes: usize = if (d.copy_x)
        types.alignUp(@as(usize, M) *| @as(usize, K) *| 2, 256)
    else
        0;
    return switch (d.plan) {
        .qmm_int_nax => blk: {
            const rows: usize = @as(usize, ceilDiv(M, 64)) *| 64;
            const xq_bytes = types.alignUp(rows *| @as(usize, K), 256);
            const xs_bytes = types.alignUp(rows *| (@as(usize, 2) *| (@as(usize, K) / 64)) *| @sizeOf(f32), 256);
            const inter_bytes: usize = if (d.split_k > 1)
                types.alignUp(@as(usize, d.split_k) *| @as(usize, M) *| @as(usize, N) *| @sizeOf(f32), 256)
            else
                0;
            break :blk xq_bytes +| xs_bytes +| inter_bytes;
        },
        .qmm_splitk_nax => blk: {
            const inter_bytes = types.alignUp(@as(usize, d.split_k) *| @as(usize, M) *| @as(usize, N) *| @sizeOf(f32), 256);
            break :blk copy_x_bytes +| inter_bytes;
        },
        .qmm_nax_staged => copy_x_bytes,
        else => 0,
    };
}

/// Pure scratch byte calculation for default BF16-activation dispatch.
pub fn scratchBytesNeededFor(
    dev_class: DeviceClass,
    supports_nax: bool,
    cores: u32,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
    x_byte_offset: usize,
    w_byte_offset: usize,
    s_byte_offset: usize,
) usize {
    return scratchBytesNeededForWithMode(
        dev_class,
        supports_nax,
        cores,
        M,
        N,
        K,
        bits,
        x_byte_offset,
        w_byte_offset,
        s_byte_offset,
        DEFAULT_DISPATCH_MODE,
    );
}

/// Exact scratch bytes needed from caller's `SlabPool` / `Arena` for an explicit `QmmDispatchMode`.
pub fn scratchBytesNeededWithMode(
    dev: Device,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
    x_byte_offset: usize,
    w_byte_offset: usize,
    s_byte_offset: usize,
    mode: QmmDispatchMode,
) usize {
    return scratchBytesNeededForWithMode(
        detectDeviceClass(dev),
        dev.info.supportsNax(),
        gpuCoreCount(dev),
        M,
        N,
        K,
        bits,
        x_byte_offset,
        w_byte_offset,
        s_byte_offset,
        mode,
    );
}

/// Exact scratch bytes needed from caller's `SlabPool` / `Arena` for default BF16 `q4G64Mlx` / `q2G64Mlx`.
/// Returns `0` when the selected MLX path is single-stage and requires no scratch buffer.
pub fn scratchBytesNeeded(
    dev: Device,
    M: u32,
    N: u32,
    K: u32,
    bits: u32,
    x_byte_offset: usize,
    w_byte_offset: usize,
    s_byte_offset: usize,
) usize {
    return scratchBytesNeededWithMode(
        dev,
        M,
        N,
        K,
        bits,
        x_byte_offset,
        w_byte_offset,
        s_byte_offset,
        DEFAULT_DISPATCH_MODE,
    );
}

/// Site 5 (#520 MM-2b): compiles `qs_mlx_nax_qmm` in its declared `primaryMode` (`.precise`,
/// M5 Max ABBA: `q4_m1_fast` 1.006x, `q4_m512_nax` 1.013x, 0 diffs) for native callers and
/// `.mlx_stock` for `mlx_abi`.
pub fn bundle(fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) KernelBundle {
    _ = order;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = SOURCE,
        .math_mode = types.resolvePrimaryMode(caller, metal_units.primaryMode(.qs_mlx_nax_qmm)),
    };
}

fn getPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, bundle(fn_name_z, order, caller));
}

pub fn getPsoForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder) Error!Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getPsoForTest is test-only");
    return getPso(dev, cache, fn_name_z, order, .native);
}

pub fn getPsoWithCallerForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getPsoWithCallerForTest is test-only");
    return getPso(dev, cache, fn_name_z, order, caller);
}

/// Site 6 (#520 MM-2b): compiles `qs_nax_ops` in its declared `primaryMode` (`.mlx_safe`,
/// confirmed on Apple M5 Ultra two-process 12-round ABBA: `q4_g64_mlx_qmv_nax` Process 2 all 6
/// shapes within 0.28%: M=4 1.0001x, M=8 0.9996x/1.0028x, M=12 1.0017x, M=16 1.0001x/1.0006x,
/// 0 diffs across all shapes) for native callers and `.mlx_stock` for `mlx_abi`.
pub fn naxOpsBundle(fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) KernelBundle {
    _ = order;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = NAX_OPS_SOURCE,
        .math_mode = types.resolvePrimaryMode(caller, metal_units.primaryMode(.qs_nax_ops)),
    };
}

fn getNaxOpsPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, naxOpsBundle(fn_name_z, order, caller));
}

pub fn getNaxOpsPsoForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder) Error!Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getNaxOpsPsoForTest is test-only");
    return getNaxOpsPso(dev, cache, fn_name_z, order, .native);
}

pub fn getNaxOpsPsoWithCallerForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getNaxOpsPsoWithCallerForTest is test-only");
    return getNaxOpsPso(dev, cache, fn_name_z, order, caller);
}

pub const Q4_QMV_QUAD_KERNELS = [_][:0]const u8{
    "qs_q4_g64_mlx_qmv_quad_d64_bf16",
    "qs_q4_g64_mlx_qmv_quad_d128_bf16",
};
pub const Q4_QMV_GENERAL_KERNELS = [_][:0]const u8{
    "qs_q4_g64_mlx_qmv_general_bf16",
};
pub const Q4_QMV_FAST_KERNELS = [_][:0]const u8{
    "qs_q4_g64_mlx_qmv_fast_bf16",
};
pub const Q4_QMV_WIDE_KERNELS = [_][:0]const u8{
    "qs_q4_g64_mlx_qmv_wide_u32_nv8_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv2_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv3_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv4_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv5_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv6_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv7_bf16",
    "qs_q4_g64_mlx_qmv_wide_vec_nv8_bf16",
};
pub const Q4_QMV_NAX_KERNELS = [_][:0]const u8{
    "qs_q4_g64_mlx_qmv_nax_m8_bf16",
    "qs_q4_g64_mlx_qmv_nax_bf16",
};
pub const Q4_QMM_INT_NAX_KERNELS = [_][:0]const u8{
    "qs_q4_g64_mlx_quantize_rows_bf16",
    "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
    "qs_q4_g64_mlx_qmm_t_int_nax_bm128_bf16",
    "qs_q4_g64_mlx_qmm_t_int_nax_splitk_bf16",
    "qs_mlx_qmm_splitk_accum_bf16_f32",
};
pub const Q4_QMM_SPLITK_NAX_KERNELS = [_][:0]const u8{
    "qs_mlx_bf16_copy",
    "qs_q4_g64_mlx_qmm_t_nax_staged_splitk_bf16",
    "qs_mlx_qmm_splitk_accum_bf16_f32",
};
pub const Q4_QMM_NAX_STAGED_KERNELS = [_][:0]const u8{
    "qs_mlx_bf16_copy",
    "qs_q4_g64_mlx_qmm_t_nax_staged_bf16",
};
pub const Q4_QMM_NAX_TGP_KERNELS = [_][:0]const u8{
    "qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16",
    "qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16",
};

pub const Q4_ALL_MLX_KERNELS = Q4_QMV_QUAD_KERNELS ++
    Q4_QMV_GENERAL_KERNELS ++
    Q4_QMV_FAST_KERNELS ++
    Q4_QMV_WIDE_KERNELS ++
    Q4_QMV_NAX_KERNELS ++
    Q4_QMM_INT_NAX_KERNELS ++
    [_][:0]const u8{
        "qs_mlx_bf16_copy",
        "qs_q4_g64_mlx_qmm_t_nax_staged_splitk_bf16",
        "qs_q4_g64_mlx_qmm_t_nax_staged_bf16",
    } ++
    Q4_QMM_NAX_TGP_KERNELS;

pub const Q2_QMV_QUAD_KERNELS = [_][:0]const u8{
    "qs_q2_g64_mlx_qmv_quad_d64_bf16",
    "qs_q2_g64_mlx_qmv_quad_d128_bf16",
};
pub const Q2_QMV_GENERAL_KERNELS = [_][:0]const u8{
    "qs_q2_g64_mlx_qmv_general_bf16",
};
pub const Q2_QMV_FAST_KERNELS = [_][:0]const u8{
    "qs_q2_g64_mlx_qmv_fast_bf16",
};
pub const Q2_QMV_WIDE_KERNELS = [_][:0]const u8{
    "qs_q2_g64_mlx_qmv_wide_u16_nv8_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv2_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv3_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv4_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv5_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv6_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv7_bf16",
    "qs_q2_g64_mlx_qmv_wide_nv8_bf16",
};
pub const Q2_QMM_SPLITK_NAX_KERNELS = [_][:0]const u8{
    "qs_mlx_bf16_copy",
    "qs_q2_g64_mlx_qmm_t_nax_staged_splitk_bf16",
    "qs_mlx_qmm_splitk_accum_bf16_f32",
};
pub const Q2_QMM_NAX_STAGED_KERNELS = [_][:0]const u8{
    "qs_mlx_bf16_copy",
    "qs_q2_g64_mlx_qmm_t_nax_staged_bf16",
};
pub const Q2_QMM_NAX_TGP_KERNELS = [_][:0]const u8{
    "qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16",
    "qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16",
};

pub const Q2_ALL_MLX_KERNELS = Q2_QMV_QUAD_KERNELS ++
    Q2_QMV_GENERAL_KERNELS ++
    Q2_QMV_FAST_KERNELS ++
    Q2_QMV_WIDE_KERNELS ++
    Q2_QMM_SPLITK_NAX_KERNELS ++
    [_][:0]const u8{
        "qs_q2_g64_mlx_qmm_t_nax_staged_bf16",
    } ++
    Q2_QMM_NAX_TGP_KERNELS;

pub const MlxQmmArg = enum(u8) {
    x = 0,
    w_q = 1,
    scales = 2,
    biases = 3,
    y = 4,
    scratch = 5,
};

pub const Q4G64MlxRoute = enum(u8) {
    qmv_quad = 0,
    qmv_general = 1,
    qmv_fast = 2,
    qmv_wide = 3,
    qmv_nax = 4,
    qmm_int_nax = 5,
    qmm_splitk_nax = 6,
    qmm_nax_staged = 7,
    qmm_nax_tgp = 8,
};

pub const Q2G64MlxRoute = enum(u8) {
    qmv_quad = 0,
    qmv_general = 1,
    qmv_fast = 2,
    qmv_wide = 3,
    qmm_splitk_nax = 4,
    qmm_nax_staged = 5,
    qmm_nax_tgp = 6,
};

pub const MlxQmmScalars = struct {
    M: u32,
    N: u32,
    K: u32,
    mode: QmmDispatchMode,
    dev_info: device.DeviceInfo,
};

pub const MlxQmmDims = struct {
    M: u32,
    N: u32,
    K: u32,
    split_k: u32,
    copy_x: bool,
    x_bytes: usize,
    inter_off: usize,
};

fn mlxQmmDimsImpl(
    comptime bits: u32,
    facts: *const op_contract.Facts(MlxQmmArg),
    s: MlxQmmScalars,
) op_contract.Error!op_contract.Need(MlxQmmArg, MlxQmmDims) {
    const xf = facts.get(.x) orelse return error.InvalidShape;
    const wf = facts.get(.w_q) orelse return error.InvalidShape;
    const sf = facts.get(.scales) orelse return error.InvalidShape;

    if (s.K == 0 or (s.K % 64) != 0) return error.InvalidShape;
    if (s.M > std.math.maxInt(i32) or s.N > std.math.maxInt(i32) or s.K > std.math.maxInt(i32)) {
        return error.InvalidShape;
    }

    const pack_factor: u64 = 32 / bits;
    const exp_x = try op_contract.checkedMulU64(s.M, s.K);
    const exp_w = try op_contract.checkedMulU64(s.N, @as(u64, s.K) / pack_factor);
    const exp_sb = try op_contract.checkedMulU64(s.N, @as(u64, s.K) / 64);
    const exp_y = try op_contract.checkedMulU64(s.M, s.N);

    if (s.M == 0 or s.N == 0) {
        return .{
            .dims = .{
                .M = s.M,
                .N = s.N,
                .K = s.K,
                .split_k = 1,
                .copy_x = false,
                .x_bytes = 0,
                .inter_off = 0,
            },
            .elems = .init(.{
                .x = exp_x,
                .w_q = exp_w,
                .scales = exp_sb,
                .biases = exp_sb,
                .y = exp_y,
                .scratch = 0,
            }),
        };
    }

    const dev_class = detectDeviceClassFromInfo(s.dev_info);
    const cores = gpuCoreCountFromInfo(s.dev_info);
    const supports_nax = s.dev_info.supportsNax();
    const x_off = op_contract.byteOffset(xf);
    const w_off = op_contract.byteOffset(wf);
    const s_off = op_contract.byteOffset(sf);
    const details = selectDispatchPlanDetailsWithMode(
        dev_class,
        supports_nax,
        cores,
        x_off,
        w_off,
        s_off,
        s.M,
        s.N,
        s.K,
        bits,
        s.mode,
    );
    const needed = scratchBytesNeededForWithMode(
        dev_class,
        supports_nax,
        cores,
        s.M,
        s.N,
        s.K,
        bits,
        x_off,
        w_off,
        s_off,
        s.mode,
    );

    var scratch_need_elems: u64 = 0;
    var x_bytes: usize = 0;
    var inter_off: usize = 0;
    if (needed > 0) {
        const scf = facts.get(.scratch) orelse return error.InvalidShape;
        if (scf.buffer_id == 0 or !op_contract.isByteOffsetAligned(scf, 16)) {
            return error.InvalidShape;
        }
        const elem_b: u64 = @intCast(scf.dtype.byteSize());
        const needed_u64: u64 = @intCast(needed);
        scratch_need_elems = (try op_contract.checkedAddU64(needed_u64, elem_b - 1)) / elem_b;
    }
    if (details.copy_x) {
        if (facts.get(.scratch) == null) return error.InvalidShape;
        const xb_u64 = try op_contract.checkedMulU64(exp_x, 2);
        x_bytes = std.math.cast(usize, xb_u64) orelse return error.InvalidShape;
        inter_off = types.alignUpChecked(x_bytes, 256) orelse return error.InvalidShape;
    }

    return .{
        .dims = .{
            .M = s.M,
            .N = s.N,
            .K = s.K,
            .split_k = details.split_k,
            .copy_x = details.copy_x,
            .x_bytes = x_bytes,
            .inter_off = inter_off,
        },
        .elems = .init(.{
            .x = exp_x,
            .w_q = exp_w,
            .scales = exp_sb,
            .biases = exp_sb,
            .y = exp_y,
            .scratch = scratch_need_elems,
        }),
    };
}

fn q4G64MlxDims(
    facts: *const op_contract.Facts(MlxQmmArg),
    s: MlxQmmScalars,
) op_contract.Error!op_contract.Need(MlxQmmArg, MlxQmmDims) {
    return mlxQmmDimsImpl(4, facts, s);
}

fn q2G64MlxDims(
    facts: *const op_contract.Facts(MlxQmmArg),
    s: MlxQmmScalars,
) op_contract.Error!op_contract.Need(MlxQmmArg, MlxQmmDims) {
    return mlxQmmDimsImpl(2, facts, s);
}

fn makeQmmArgsContract(comptime Route: type) std.enums.EnumArray(MlxQmmArg, op_contract.ArgContract(Route)) {
    const rc_all = op_contract.LayoutCap(Route).initFill(.row_contiguous);
    return .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
        .w_q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
        .scales = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(MlxQmmArg.x),
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
        .biases = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(MlxQmmArg.x),
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
        .y = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(MlxQmmArg.x),
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
        .scratch = .{
            .role = .buffer_rw,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.any,
            .dtype_as = null,
            .layout = rc_all,
            .extent = .at_least,
            .in_place_with = null,
        },
    });
}

pub const q4_g64_mlx_contract: op_contract.OpContract(
    MlxQmmArg,
    Q4G64MlxRoute,
    MlxQmmScalars,
    MlxQmmDims,
) = .{
    .args = makeQmmArgsContract(Q4G64MlxRoute),
    .kernels = .init(.{
        .qmv_quad = &Q4_QMV_QUAD_KERNELS,
        .qmv_general = &Q4_QMV_GENERAL_KERNELS,
        .qmv_fast = &Q4_QMV_FAST_KERNELS,
        .qmv_wide = &Q4_QMV_WIDE_KERNELS,
        .qmv_nax = &Q4_QMV_NAX_KERNELS,
        .qmm_int_nax = &Q4_QMM_INT_NAX_KERNELS,
        .qmm_splitk_nax = &Q4_QMM_SPLITK_NAX_KERNELS,
        .qmm_nax_staged = &Q4_QMM_NAX_STAGED_KERNELS,
        .qmm_nax_tgp = &Q4_QMM_NAX_TGP_KERNELS,
    }),
    .dims = q4G64MlxDims,
};

pub const q2_g64_mlx_contract: op_contract.OpContract(
    MlxQmmArg,
    Q2G64MlxRoute,
    MlxQmmScalars,
    MlxQmmDims,
) = .{
    .args = makeQmmArgsContract(Q2G64MlxRoute),
    .kernels = .init(.{
        .qmv_quad = &Q2_QMV_QUAD_KERNELS,
        .qmv_general = &Q2_QMV_GENERAL_KERNELS,
        .qmv_fast = &Q2_QMV_FAST_KERNELS,
        .qmv_wide = &Q2_QMV_WIDE_KERNELS,
        .qmm_splitk_nax = &Q2_QMM_SPLITK_NAX_KERNELS,
        .qmm_nax_staged = &Q2_QMM_NAX_STAGED_KERNELS,
        .qmm_nax_tgp = &Q2_QMM_NAX_TGP_KERNELS,
    }),
    .dims = q2G64MlxDims,
};

fn q4G64MlxRoute(
    dev: Device,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    M: u32,
    N: u32,
    K: u32,
    mode: QmmDispatchMode,
) Error!Q4G64MlxRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (M == 0 or N == 0 or K == 0 or (K % 64) != 0) return .qmv_general;
    const details = selectDispatchPlanDetailsWithMode(
        detectDeviceClass(dev),
        dev.info.supportsNax(),
        gpuCoreCount(dev),
        op_contract.byteOffset(x.facts()),
        op_contract.byteOffset(w_q.facts()),
        op_contract.byteOffset(scales.facts()),
        M,
        N,
        K,
        4,
        mode,
    );
    return switch (details.plan) {
        .qmv_quad => .qmv_quad,
        .qmv_general => .qmv_general,
        .qmv_fast => .qmv_fast,
        .qmv_wide => .qmv_wide,
        .qmv_nax => .qmv_nax,
        .qmm_int_nax => .qmm_int_nax,
        .qmm_splitk_nax => .qmm_splitk_nax,
        .qmm_nax_staged => .qmm_nax_staged,
        .qmm_nax_tgp => .qmm_nax_tgp,
    };
}

fn q2G64MlxRoute(
    dev: Device,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    M: u32,
    N: u32,
    K: u32,
) Error!Q2G64MlxRoute {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (M == 0 or N == 0 or K == 0 or (K % 64) != 0) return .qmv_general;
    const details = selectDispatchPlanDetailsWithMode(
        detectDeviceClass(dev),
        dev.info.supportsNax(),
        gpuCoreCount(dev),
        op_contract.byteOffset(x.facts()),
        op_contract.byteOffset(w_q.facts()),
        op_contract.byteOffset(scales.facts()),
        M,
        N,
        K,
        2,
        .bf16,
    );
    return switch (details.plan) {
        .qmv_quad => .qmv_quad,
        .qmv_general => .qmv_general,
        .qmv_fast => .qmv_fast,
        .qmv_wide, .qmv_nax => .qmv_wide,
        .qmm_splitk_nax => .qmm_splitk_nax,
        .qmm_nax_staged, .qmm_int_nax => .qmm_nax_staged,
        .qmm_nax_tgp => .qmm_nax_tgp,
    };
}

fn dispatchCopyXAligned(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    dst_view: Tensor,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const ticket = v.ticket();
    const count = std.math.mul(usize, @as(usize, v.dims.M), @as(usize, v.dims.K)) catch return Error.InvalidShape;
    const count_u32 = std.math.cast(u32, count) orelse return Error.InvalidShape;
    const pso = try getPso(dev, cache, "qs_mlx_bf16_copy", order, caller);
    const params: QsMlxCopyParams = .{ .count = count };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(dst_view, 1);
    try enc.setValue(QsMlxCopyParams, &params, 2);
    try enc.launchThreads(ticket, .{ count_u32, 1, 1 }, .{ @min(count_u32, 256), 1, 1 });
    if (enc.recorder == null) enc.memoryBarrierBuffers();
}

/// Port of MLX `get_block_dims_common(dim0, dim1, 1, 10)` clamped to `max_threads`.
pub fn getBlockDims2d(dim0: u32, dim1: u32, max_threads: u32) [3]u32 {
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

fn dispatchSplitKAccum(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    inter_view: Tensor,
    y: Tensor,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const split_k = v.dims.split_k;
    const ticket = v.ticket();
    const accum_pso = try getPso(dev, cache, "qs_mlx_qmm_splitk_accum_bf16_f32", order, caller);
    const accum_params: QsMlxQmmSplitKAccumParams = .{
        .k_partitions = @intCast(split_k),
        .ldd = @intCast(N),
        .M = @intCast(M),
        .partition_stride = @as(i64, M) * @as(i64, N),
    };
    const tg = getBlockDims2d(N, M, accum_pso.max_tg_threads);
    try enc.bindPipeline(ticket, accum_pso);
    try enc.setTensorReadOnly(inter_view, 0);
    try enc.setTensor(y, 1);
    try enc.setValue(QsMlxQmmSplitKAccumParams, &accum_params, 2);
    try enc.launchThreads(ticket, .{ N, M, 1 }, tg);
}

fn dispatchQmvFast(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    comptime bits: u32,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const fn_name: [:0]const u8 = if (bits == 4)
        "qs_q4_g64_mlx_qmv_fast_bf16"
    else
        "qs_q2_g64_mlx_qmv_fast_bf16";
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

fn dispatchQmvGeneral(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    comptime bits: u32,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const fn_name: [:0]const u8 = if (bits == 4)
        "qs_q4_g64_mlx_qmv_general_bf16"
    else
        "qs_q2_g64_mlx_qmv_general_bf16";
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ M, ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

fn dispatchQmvQuad(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    comptime bits: u32,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const fn_name: [:0]const u8 = if (bits == 4)
        (if (K == 64) "qs_q4_g64_mlx_qmv_quad_d64_bf16" else "qs_q4_g64_mlx_qmv_quad_d128_bf16")
    else
        (if (K == 64) "qs_q2_g64_mlx_qmv_quad_d64_bf16" else "qs_q2_g64_mlx_qmv_quad_d128_bf16");
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ M, ceilDiv(N, 64), 1 }, .{ 32, 1, 1 });
}

fn dispatchQ4QmvNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    v: op_contract.Validated(Q4G64MlxRoute, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const fn_name: [:0]const u8 = if (M <= 8) "qs_q4_g64_mlx_qmv_nax_m8_bf16" else "qs_q4_g64_mlx_qmv_nax_bf16";
    const pso = try getNaxOpsPso(dev, cache, fn_name, order, caller);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ N / 32, 1, 1 }, .{ 32, 8, 1 });
}

fn dispatchQmvWide(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    comptime bits: u32,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const aligned16 = op_contract.isByteOffsetAligned(x.facts(), 16);
    const n_tiles = ceilDiv(M, 8);
    const vecs_per_tg: u32 = if (aligned16) ceilDiv(M, n_tiles) else 8;
    const fn_name: [:0]const u8 = if (bits == 4) blk: {
        if (!aligned16) break :blk "qs_q4_g64_mlx_qmv_wide_u32_nv8_bf16";
        break :blk switch (vecs_per_tg) {
            2 => "qs_q4_g64_mlx_qmv_wide_vec_nv2_bf16",
            3 => "qs_q4_g64_mlx_qmv_wide_vec_nv3_bf16",
            4 => "qs_q4_g64_mlx_qmv_wide_vec_nv4_bf16",
            5 => "qs_q4_g64_mlx_qmv_wide_vec_nv5_bf16",
            6 => "qs_q4_g64_mlx_qmv_wide_vec_nv6_bf16",
            7 => "qs_q4_g64_mlx_qmv_wide_vec_nv7_bf16",
            else => "qs_q4_g64_mlx_qmv_wide_vec_nv8_bf16",
        };
    } else blk: {
        if (!aligned16) break :blk "qs_q2_g64_mlx_qmv_wide_u16_nv8_bf16";
        break :blk switch (vecs_per_tg) {
            2 => "qs_q2_g64_mlx_qmv_wide_nv2_bf16",
            3 => "qs_q2_g64_mlx_qmv_wide_nv3_bf16",
            4 => "qs_q2_g64_mlx_qmv_wide_nv4_bf16",
            5 => "qs_q2_g64_mlx_qmv_wide_nv5_bf16",
            6 => "qs_q2_g64_mlx_qmv_wide_nv6_bf16",
            7 => "qs_q2_g64_mlx_qmv_wide_nv7_bf16",
            else => "qs_q2_g64_mlx_qmv_wide_nv8_bf16",
        };
    };
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const params: QsMlxQmvParams = .{ .M = M, .N = N, .K = K, .vecs_per_tg = vecs_per_tg };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w_q, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmvParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ ceilDiv(M, vecs_per_tg), ceilDiv(N, 8), 1 }, .{ 64, 1, 1 });
}

fn prepareEffX(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    scratch_opt: ?Tensor,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!Tensor {
    if (!v.dims.copy_x) return x;
    const scratch = scratch_opt orelse return Error.InvalidShape;
    const x_copy_view = try scratch.subviewBytes(0, v.dims.x_bytes);
    try dispatchCopyXAligned(Route, dev, cache, enc, x, x_copy_view, v, order, caller);
    return x_copy_view;
}

fn dispatchQmmNaxStaged(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
    comptime bits: u32,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const eff_x = try prepareEffX(Route, dev, cache, enc, x, scratch_opt, v, order, caller);
    const ticket = v.ticket();
    const fn_name: [:0]const u8 = if (bits == 4)
        "qs_q4_g64_mlx_qmm_t_nax_staged_bf16"
    else
        "qs_q2_g64_mlx_qmm_t_nax_staged_bf16";
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const tiles_n: u32 = N / 64;
    const tiles_m: u32 = ceilDiv(M, 64);
    const params: QsMlxQmmParams = .{
        .K = @intCast(K),
        .N = @intCast(N),
        .M = @intCast(M),
        .swizzle_log = 0,
        .tiles_n = @intCast(tiles_n),
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(eff_x, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmmParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ tiles_n, tiles_m, 1 }, .{ 128, 1, 1 });
}

fn dispatchQmmNaxSplitK(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
    comptime bits: u32,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    const split_k = v.dims.split_k;
    if (M == 0 or N == 0) return;
    const scratch = scratch_opt orelse return Error.InvalidShape;
    const eff_x = try prepareEffX(Route, dev, cache, enc, x, scratch_opt, v, order, caller);
    const ticket = v.ticket();
    const mn = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
    const inter_elems = std.math.mul(usize, @as(usize, split_k), mn) catch return Error.InvalidShape;
    const inter_bytes = std.math.mul(usize, inter_elems, @sizeOf(f32)) catch return Error.InvalidShape;
    const inter_view = try scratch.subviewBytes(v.dims.inter_off, inter_bytes);

    const fn_name: [:0]const u8 = if (bits == 4)
        "qs_q4_g64_mlx_qmm_t_nax_staged_splitk_bf16"
    else
        "qs_q2_g64_mlx_qmm_t_nax_staged_splitk_bf16";
    const pso = try getPso(dev, cache, fn_name, order, caller);
    const tiles_n: u32 = N / 64;
    const tiles_m: u32 = ceilDiv(M, 64);
    const params: QsMlxQmmParams = .{
        .K = @intCast(K),
        .N = @intCast(N),
        .M = @intCast(M),
        .k_partition_size = @intCast(K / split_k),
        .split_k_partition_stride = @as(i64, M) * @as(i64, N),
        .swizzle_log = 0,
        .tiles_n = @intCast(tiles_n),
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(eff_x, 3);
    try enc.setTensor(inter_view, 4);
    try enc.setValue(QsMlxQmmParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ tiles_n, tiles_m, split_k }, .{ 128, 1, 1 });

    // During ReplayGraph capture (`enc.recorder != null`), `replay.zig` tracks RAW dependency
    // on `inter_view` (written here, read-only in `dispatchSplitKAccum`) without a global fence.
    if (enc.recorder == null) enc.memoryBarrierBuffers();
    try dispatchSplitKAccum(Route, dev, cache, enc, inter_view, y, v, order, caller);
}

fn dispatchQmmNaxTgp(
    comptime Route: type,
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    comptime bits: u32,
    v: op_contract.Validated(Route, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    if (M == 0 or N == 0) return;
    const ticket = v.ticket();
    const bm: u32 = if (M <= 32) 32 else 64;
    const aligned_n = (N % 64) == 0;
    const fn_name: [:0]const u8 = if (bits == 4) (if (bm == 32)
        (if (aligned_n) "qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16" else "qs_q4_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16")
    else
        (if (aligned_n) "qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16" else "qs_q4_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16")) else (if (bm == 32)
        (if (aligned_n) "qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln1_bf16" else "qs_q2_g64_mlx_qmm_t_nax_tgp_bm32_aln0_bf16")
    else
        (if (aligned_n) "qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln1_bf16" else "qs_q2_g64_mlx_qmm_t_nax_tgp_bm64_aln0_bf16"));

    const pso = try getPso(dev, cache, fn_name, order, caller);
    const tiles_n: u32 = ceilDiv(N, 64);
    const tiles_m: u32 = ceilDiv(M, bm);
    const params: QsMlxQmmParams = .{
        .K = @intCast(K),
        .N = @intCast(N),
        .M = @intCast(M),
        .swizzle_log = 0,
        .tiles_n = @intCast(tiles_n),
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(y, 4);
    try enc.setValue(QsMlxQmmParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ tiles_n, tiles_m, 1 }, .{ 32, 2, 2 });
}

fn dispatchQ4IntNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    scratch_opt: ?Tensor,
    mode: QmmDispatchMode,
    v: op_contract.Validated(Q4G64MlxRoute, MlxQmmDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const M = v.dims.M;
    const N = v.dims.N;
    const K = v.dims.K;
    const split_k = v.dims.split_k;
    if (M == 0 or N == 0) return;
    const scratch = scratch_opt orelse return Error.InvalidShape;
    const ticket = v.ticket();
    const rows: usize = std.math.mul(usize, @as(usize, ceilDiv(M, 64)), 64) catch return Error.InvalidShape;
    const xq_raw = std.math.mul(usize, rows, @as(usize, K)) catch return Error.InvalidShape;
    const xq_bytes = types.alignUp(xq_raw, 256);
    const xs_elems = std.math.mul(usize, rows, @as(usize, 2) * (@as(usize, K) / 64)) catch return Error.InvalidShape;
    const xs_raw = std.math.mul(usize, xs_elems, @sizeOf(f32)) catch return Error.InvalidShape;
    const xs_bytes = types.alignUp(xs_raw, 256);
    const inter_raw: usize = if (split_k > 1) blk: {
        const mn = std.math.mul(usize, @as(usize, M), @as(usize, N)) catch return Error.InvalidShape;
        const elems = std.math.mul(usize, @as(usize, split_k), mn) catch return Error.InvalidShape;
        break :blk std.math.mul(usize, elems, @sizeOf(f32)) catch return Error.InvalidShape;
    } else 0;

    const off_xs = xq_bytes;
    const off_inter = std.math.add(usize, xq_bytes, xs_bytes) catch return Error.InvalidShape;
    const xq_view = try scratch.subviewBytes(0, xq_raw);
    const xs_view = try scratch.subviewBytes(off_xs, xs_raw);

    // Stage 1: quantize BF16 activations to int8 + per-group float scales & BF16 hi/lo sums.
    const q_pso = try getPso(dev, cache, "qs_q4_g64_mlx_quantize_rows_bf16", order, caller);
    const q_params: QsMlxQuantizeRowsParams = .{ .K = @intCast(K), .M = @intCast(M) };
    const tx: u32 = ceilDiv(K / 8, 32) * 32;
    try enc.bindPipeline(ticket, q_pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensor(xq_view, 1);
    try enc.setTensor(xs_view, 2);
    try enc.setValue(QsMlxQuantizeRowsParams, &q_params, 3);
    try enc.launchThreads(ticket, .{ tx, M, 1 }, .{ @min(tx, 256), 1, 1 });

    if (enc.recorder == null) enc.memoryBarrierBuffers();

    // Stage 2: INT8 NAX QMM (`split_k == 1` writes BF16 `y` directly; `split_k > 1` writes f32 partials + accum).
    const tiles_n: u32 = N / 64;
    if (split_k == 1) {
        const tiles_m128: u32 = ceilDiv(M, 128);
        const use_bm128 = switch (mode) {
            .bf16 => unreachable,
            .int8_auto => (M >= 128) and (tiles_n >= 128),
            .int8_bm64 => false,
            .int8_bm128 => true,
        };
        const tiles_m: u32 = if (use_bm128) tiles_m128 else ceilDiv(M, 64);
        const pso = try getPso(dev, cache, if (use_bm128) "qs_q4_g64_mlx_qmm_t_int_nax_bm128_bf16" else "qs_q4_g64_mlx_qmm_t_int_nax_bf16", order, caller);
        const params: QsMlxQmmParams = .{
            .K = @intCast(K),
            .N = @intCast(N),
            .M = @intCast(M),
            .swizzle_log = 0,
            .tiles_n = @intCast(tiles_n),
        };
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(w_q, 0);
        try enc.setTensorReadOnly(scales, 1);
        try enc.setTensorReadOnly(biases, 2);
        try enc.setTensorReadOnly(xq_view, 3);
        try enc.setTensorReadOnly(xs_view, 4);
        try enc.setTensor(y, 5);
        try enc.setValue(QsMlxQmmParams, &params, 6);
        try enc.launchThreadgroups(ticket, .{ tiles_n, tiles_m, 1 }, .{ if (use_bm128) 256 else 128, 1, 1 });
        return;
    }

    const tiles_m: u32 = ceilDiv(M, 64);

    const inter_view = try scratch.subviewBytes(off_inter, inter_raw);
    const pso = try getPso(dev, cache, "qs_q4_g64_mlx_qmm_t_int_nax_splitk_bf16", order, caller);
    const params: QsMlxQmmParams = .{
        .K = @intCast(K),
        .N = @intCast(N),
        .M = @intCast(M),
        .k_partition_size = @intCast(K / split_k),
        .split_k_partition_stride = @as(i64, M) * @as(i64, N),
        .swizzle_log = 0,
        .tiles_n = @intCast(tiles_n),
    };
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(w_q, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(xq_view, 3);
    try enc.setTensorReadOnly(xs_view, 4);
    try enc.setTensor(inter_view, 5);
    try enc.setValue(QsMlxQmmParams, &params, 6);
    try enc.launchThreadgroups(ticket, .{ tiles_n, tiles_m, split_k }, .{ 128, 1, 1 });

    if (enc.recorder == null) enc.memoryBarrierBuffers();
    try dispatchSplitKAccum(Q4G64MlxRoute, dev, cache, enc, inter_view, y, v, order, caller);
}

/// Exact `MathOrder.mlx` Q4-G64 dispatcher for ALL `M >= 1` (`qmv_quad`, `qmv_general`,
/// `qmv_fast`, `qmv_wide`, `qmv_nax`, `qmm_int_nax`, `qmm_splitk_nax`, `qmm_nax_staged`, `qmm_nax_tgp`).
/// Caller must pass `scratch_opt` with at least `scratchBytesNeeded(...)` bytes when non-zero.
pub fn q4G64Mlx(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    scratch_opt: ?Tensor,
    mode: QmmDispatchMode,
    order: MathOrder,
) Error!void {
    return q4G64MlxWithCaller(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, scratch_opt, mode, order, .native);
}

pub fn q4G64MlxWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    scratch_opt: ?Tensor,
    mode: QmmDispatchMode,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try q4G64MlxRoute(dev, x, w_q, scales, M, N, K, mode);
    const facts: op_contract.Facts(MlxQmmArg) = .init(.{
        .x = x.facts(),
        .w_q = w_q.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .y = y.facts(),
        .scratch = if (scratch_opt) |sc| sc.facts() else null,
    });
    const scalars: MlxQmmScalars = .{
        .M = M,
        .N = N,
        .K = K,
        .mode = mode,
        .dev_info = dev.info,
    };
    const v = try op_contract.validate(&q4_g64_mlx_contract, r, &facts, scalars);
    switch (v.route) {
        .qmv_quad => try dispatchQmvQuad(Q4G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 4, v, order, caller),
        .qmv_general => try dispatchQmvGeneral(Q4G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 4, v, order, caller),
        .qmv_fast => try dispatchQmvFast(Q4G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 4, v, order, caller),
        .qmv_wide => try dispatchQmvWide(Q4G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 4, v, order, caller),
        .qmv_nax => try dispatchQ4QmvNax(dev, cache, enc, x, w_q, scales, biases, y, v, order, caller),
        .qmm_int_nax => try dispatchQ4IntNax(dev, cache, enc, x, w_q, scales, biases, y, scratch_opt, mode, v, order, caller),
        .qmm_splitk_nax => try dispatchQmmNaxSplitK(Q4G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, scratch_opt, 4, v, order, caller),
        .qmm_nax_staged => try dispatchQmmNaxStaged(Q4G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, scratch_opt, 4, v, order, caller),
        .qmm_nax_tgp => try dispatchQmmNaxTgp(Q4G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 4, v, order, caller),
    }
}

/// Exact `MathOrder.mlx` Q2-G64 dispatcher for ALL `M >= 1` (`qmv_quad`, `qmv_general`,
/// `qmv_fast`, `qmv_wide`, `qmm_splitk_nax`, `qmm_nax_staged`, `qmm_nax_tgp`).
/// Caller must pass `scratch_opt` with at least `scratchBytesNeeded(...)` bytes when non-zero.
pub fn q2G64Mlx(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    scratch_opt: ?Tensor,
    order: MathOrder,
) Error!void {
    return q2G64MlxWithCaller(dev, cache, enc, x, w_q, scales, biases, y, M, N, K, scratch_opt, order, .native);
}

pub fn q2G64MlxWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    x: Tensor,
    w_q: Tensor,
    scales: Tensor,
    biases: Tensor,
    y: Tensor,
    M: u32,
    N: u32,
    K: u32,
    scratch_opt: ?Tensor,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try q2G64MlxRoute(dev, x, w_q, scales, M, N, K);
    const facts: op_contract.Facts(MlxQmmArg) = .init(.{
        .x = x.facts(),
        .w_q = w_q.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .y = y.facts(),
        .scratch = if (scratch_opt) |sc| sc.facts() else null,
    });
    const scalars: MlxQmmScalars = .{
        .M = M,
        .N = N,
        .K = K,
        .mode = .bf16,
        .dev_info = dev.info,
    };
    const v = try op_contract.validate(&q2_g64_mlx_contract, r, &facts, scalars);
    switch (v.route) {
        .qmv_quad => try dispatchQmvQuad(Q2G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 2, v, order, caller),
        .qmv_general => try dispatchQmvGeneral(Q2G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 2, v, order, caller),
        .qmv_fast => try dispatchQmvFast(Q2G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 2, v, order, caller),
        .qmv_wide => try dispatchQmvWide(Q2G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 2, v, order, caller),
        .qmm_splitk_nax => try dispatchQmmNaxSplitK(Q2G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, scratch_opt, 2, v, order, caller),
        .qmm_nax_staged => try dispatchQmmNaxStaged(Q2G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, scratch_opt, 2, v, order, caller),
        .qmm_nax_tgp => try dispatchQmmNaxTgp(Q2G64MlxRoute, dev, cache, enc, x, w_q, scales, biases, y, 2, v, order, caller),
    }
}

test "selectDispatchPlan matches MLX quantized.cpp on 80-core M5 Ultra" {
    // Q4-G64 M=1..16
    try std.testing.expectEqual(DispatchPlan.qmv_fast, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 1, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_wide, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 2, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_wide, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 3, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_nax, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 4, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_nax, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 16, 2048, 10240, 4));

    // Q4-G64 WEB S=26 shapes:
    //   kv_proj (M=26, N=512, K=2048): vector_limit=32, M*N=13312 < 16384 -> qmv_wide!
    try std.testing.expectEqual(DispatchPlan.qmv_wide, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 26, 512, 2048, 4));
    //   w.fc (M=26, N=2048, K=10240): vector_limit=12 -> qmm_splitk_nax (split_k=4)!
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 26, 2048, 10240, 4));
    try std.testing.expectEqual(@as(u32, 4), qmmNaxKPartitionsFor(80, 26, 2048, 10240));

    // Q4-G64 M=64, 128 on w.fc (tiles=32, 64 < 120) -> qmm_splitk_nax (split_k=4)!
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 64, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 128, 2048, 10240, 4));

    // Q4-G64 16K prefill M=2048 shapes default to BF16-activation qmm_nax_staged (int8 off by default);
    // explicit .int8_auto opts into qmm_int_nax (split_k=1).
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 2048, 512, 2048, 4));
    try std.testing.expectEqual(DispatchPlan.qmm_int_nax, selectDispatchPlanDetailsWithMode(.ultra, true, 80, 0, 0, 0, 2048, 512, 2048, 4, .int8_auto).plan);
    try std.testing.expectEqual(@as(u32, 1), qmmIntNaxKPartitionsFor(80, 2048, 512, 2048));
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 2048, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmm_int_nax, selectDispatchPlanDetailsWithMode(.ultra, true, 80, 0, 0, 0, 2048, 2048, 10240, 4, .int8_auto).plan);
    try std.testing.expectEqual(@as(u32, 1), qmmIntNaxKPartitionsFor(80, 2048, 2048, 10240));

    // Q4-G64 M=256 N=2048 K=10240 defaults to BF16 qmm_splitk_nax (split_k=2); explicit .int8_auto -> qmm_int_nax (split_k=2).
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 256, 2048, 10240, 4));
    try std.testing.expectEqual(@as(u32, 2), qmmNaxKPartitionsFor(80, 256, 2048, 10240));
    try std.testing.expectEqual(DispatchPlan.qmm_int_nax, selectDispatchPlanDetailsWithMode(.ultra, true, 80, 0, 0, 0, 256, 2048, 10240, 4, .int8_auto).plan);
    try std.testing.expectEqual(@as(u32, 2), qmmIntNaxKPartitionsFor(80, 256, 2048, 10240));

    // Q2-G64 on M=2048 (bits != 4 skips qmm_int_nax even with .int8_auto) -> qmm_nax_staged!
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 2048, 2048, 10240, 2));
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlanDetailsWithMode(.ultra, true, 80, 0, 0, 0, 2048, 2048, 10240, 2, .int8_auto).plan);

    // Q2-G64 oracle shapes:
    //   M=1, N=4096, K=2048 -> qmv_fast
    try std.testing.expectEqual(DispatchPlan.qmv_fast, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 1, 4096, 2048, 2));
    //   M=2, N=4096, K=2048 -> qmv_wide
    try std.testing.expectEqual(DispatchPlan.qmv_wide, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 2, 4096, 2048, 2));
    //   M=8, N=4096, K=2048 -> qmm_splitk_nax (split_k=4)!
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 8, 4096, 2048, 2));
    try std.testing.expectEqual(@as(u32, 4), qmmNaxKPartitionsFor(80, 8, 4096, 2048));

    // dispatch counterexample #12: K == 64 or K == 128 routes to qmv_quad (both Q4 and Q2, M=1 and M=2)
    try std.testing.expectEqual(DispatchPlan.qmv_quad, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 1, 256, 64, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_quad, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 2, 256, 128, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_quad, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 1, 256, 128, 2));

    // dispatch counterexample #13: M == 1 with K % 512 != 0 (and K > 128) routes to qmv_general
    try std.testing.expectEqual(DispatchPlan.qmv_general, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 1, 2048, 256, 4));
    try std.testing.expectEqual(DispatchPlan.qmv_general, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 1, 2048, 384, 2));

    // Scratch byte calculations
    try std.testing.expectEqual(@as(usize, 0), scratchBytesNeededFor(.ultra, true, 80, 1, 2048, 10240, 4, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 0), scratchBytesNeededFor(.ultra, true, 80, 8, 2048, 10240, 4, 0, 0, 0));
    try std.testing.expect(scratchBytesNeededFor(.ultra, true, 80, 26, 2048, 10240, 4, 0, 0, 0) >= 4 * 26 * 2048 * 4);
    try std.testing.expectEqual(@as(usize, 0), scratchBytesNeededFor(.ultra, true, 80, 2048, 2048, 10240, 4, 0, 0, 0));
    try std.testing.expect(scratchBytesNeededForWithMode(.ultra, true, 80, 2048, 2048, 10240, 4, 0, 0, 0, .int8_auto) > 0);
    // Unaligned x_byte_offset % 8 != 0 on split-K path adds aligned x copy bytes
    const aligned_sk = scratchBytesNeededFor(.ultra, true, 80, 26, 2048, 10240, 4, 0, 0, 0);
    const unaligned_sk = scratchBytesNeededFor(.ultra, true, 80, 26, 2048, 10240, 4, 2, 0, 0);
    try std.testing.expectEqual(aligned_sk + types.alignUp(26 * 10240 * 2, 256), unaligned_sk);
}

test "selectDispatchPlan defaults Q4-G64 M>=32 served shapes to BF16 path (int8 off by default)" {
    // Served Q4-G64 prefill and drafter shapes (M >= 32, 2*tiles >= 3*cores) must route to the
    // BF16-activation qmm_nax_staged path by default (never qmm_int_nax) with zero scratch bytes
    // when aligned, matching the server FP pin ("off until the contract proves it").
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 2048, 512, 2048, 4));
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 2048, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmm_splitk_nax, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 256, 2048, 10240, 4));
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 128, 12288, 2048, 4));
    try std.testing.expectEqual(DispatchPlan.qmm_nax_staged, selectDispatchPlan(.ultra, true, 80, 0, 0, 0, 520, 1024, 512, 4));
    try std.testing.expectEqual(@as(usize, 0), scratchBytesNeededFor(.ultra, true, 80, 2048, 2048, 10240, 4, 0, 0, 0));
    try std.testing.expectEqual(@as(usize, 0), scratchBytesNeededFor(.ultra, true, 80, 128, 12288, 2048, 4, 0, 0, 0));
}
