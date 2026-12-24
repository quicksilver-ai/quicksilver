//! Exact MLX NAX BF16 Attention Dispatchers for Quicksilver (`MathOrder.mlx` 0-ULP parity
//! + full Apple Silicon M5 / Apple10 NAX prefill & split-KV verify throughput).
//!
//! Ported from Apple MLX `scaled_dot_product_attention.cpp` + `steel_attention_nax.h` +
//! `sdpa_vector.h` (`sdpa_split_reduce`), MIT License.
//! Pipeline math mode is owned by `math_mode.resolveFromOrder`.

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

pub const SOURCE: []const u8 = metal_units.get(.qs_mlx_nax_sdpa).source;
pub const STOCK_NAX_SOURCE: []const u8 = metal_units.get(.kg_ops_mlx_steel_attention_nax).source;

pub const SplitNaxBlocks = struct {
    blocks: u32,
    split_blocks: u32,
};

const QsMlxAttnParams = extern struct {
    B: i32,
    H: i32,
    D: i32,

    qL: i32,
    kL: i32,

    gqa_factor: i32,
    scale: f32,

    NQ: i32,
    NK: i32,

    NQ_aligned: i32,
    NK_aligned: i32,

    qL_rem: i32,
    kL_rem: i32,
    qL_off: i32,

    align_Q: u32,
    align_K: u32,
    do_causal: u32,
    split_blocks: i32,

    Q_strides: [3]i64,
    K_strides: [3]i64,
    V_strides: [3]i64,
    O_strides: [3]i64,
};

const QsMlxSplitReduceParams = extern struct {
    blocks: i32,
    _pad: i32 = 0,
    out_strides: [3]i64,
};

/// Exact binary layout of Stock MLX `mlx::steel::AttnParams` (`steel/attn/params.h`).
const StockAttnParams = extern struct {
    B: i32,
    H: i32,
    D: i32,
    qL: i32,
    kL: i32,
    gqa_factor: i32,
    scale: f32,
    NQ: i32,
    NK: i32,
    NQ_aligned: i32,
    NK_aligned: i32,
    qL_rem: i32,
    kL_rem: i32,
    qL_off: i32,
    Q_strides: [3]i64,
    K_strides: [3]i64,
    V_strides: [3]i64,
    O_strides: [3]i64,
};

/// Exact binary layout of Stock MLX `mlx::steel::AttnMaskParams` (`steel/attn/params.h`).
const StockAttnMaskParams = extern struct {
    M_strides: [3]i64,
};

comptime {
    std.debug.assert(@sizeOf(QsMlxAttnParams) == 168);
    std.debug.assert(@offsetOf(QsMlxAttnParams, "Q_strides") == 72);
    std.debug.assert(@offsetOf(QsMlxAttnParams, "O_strides") == 144);
    std.debug.assert(@sizeOf(QsMlxSplitReduceParams) == 32);
    std.debug.assert(@offsetOf(QsMlxSplitReduceParams, "out_strides") == 8);
    std.debug.assert(@sizeOf(StockAttnParams) == 152);
    std.debug.assert(@offsetOf(StockAttnParams, "Q_strides") == 56);
    std.debug.assert(@offsetOf(StockAttnParams, "O_strides") == 128);
    std.debug.assert(@sizeOf(StockAttnMaskParams) == 24);
}

const ceilDiv = types.ceilDiv;

/// Site 7 (#520 D5 exception): native `fast_lossless` stays `.fast` because D=256 full NAX
/// (`qs_mlx_attn_nax_dsplit_bf16_d256`) regresses across all three safe modes on Apple M5 Max
/// (8-round interleaved ABBA: S=1024 `437.0us -> 466.2us` +6.69% `.mlx_safe` / `465.0us` +6.42%
/// `.mlx_stock` / `459.9us` +5.24% `.precise`; S=2048 `1475.9us -> 1550.2us` +5.03% `.mlx_safe` /
/// `1558.8us` +5.61% `.mlx_stock` / `1519.5us` +2.95% `.precise`; `safe_vs_stock=0` diffs).
/// `mlx_abi` (`mlx_fast_scaled_dot_product_attention`) compiles `.mlx_stock` per `#562` D1 / `#919`.
pub fn bundle(fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = SOURCE,
        .math_mode = types.resolveFromOrder(caller, order),
    };
}

fn getPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder, caller: MathCaller) Error!Pipeline {
    return cache.getOrCompileBundle(dev, bundle(fn_name_z, order, caller));
}

pub fn getPsoForTest(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8, order: MathOrder) Error!Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getPsoForTest is test-only");
    return getPso(dev, cache, fn_name_z, order, .native);
}

/// Single-owner Stock MLX 0.33.0 architecture suffix letter (`d.get_architecture().back()`):
/// the last character of `MTLDevice.architecture.name` when one was observed,
/// falling back to `skuTier()` only when no architecture string is populated (synthetic unit tests).
pub fn stockArchChar(info: device.DeviceInfo) u8 {
    // MLX takes the last character of any name (`get_architecture().back()`): "paravirtual" gives 'l', not a base GPU.
    const observed = info.observation.archNameSlice();
    const name = if (observed.len > 0) observed else info.archName();
    if (name.len > 0) return name[name.len - 1];
    return switch (info.skuTier()) {
        .ultra => 'd',
        .max => 's',
        .pro => 'c',
        .base => 'g',
    };
}

/// 1:1 port of Stock MLX 0.33.0 `mlx/backend/metal/scaled_dot_product_attention.cpp:712-718`
/// (`visible_keys`): upper bound on the number of keys one query reads.
pub fn stockVisibleKeys(n: u32, q_len: u32, window_size: i32, do_causal: bool) u32 {
    if (window_size <= 0) return n;
    const ws: u64 = @intCast(window_size);
    const span: u64 = if (do_causal) ws else 2 * ws;
    const bounded: u64 = span + @as(u64, q_len) - 1;
    return @intCast(@min(@as(u64, n), bounded));
}

/// 1:1 port of Stock MLX 0.33.0 `mlx/backend/metal/scaled_dot_product_attention.cpp:1066,1081-1083`:
/// NAX target threadgroups = 320 on Pro/Max/Ultra (`devc == 'c' || 's' || 'd'`),
/// halved to 160 only on base/phone GPUs (`devc == 'g' || devc == 'p'`).
pub fn targetTgsForInfo(info: device.DeviceInfo) u32 {
    const devc = stockArchChar(info);
    return if (devc == 'g' or devc == 'p') 160 else 320;
}

/// 1:1 port of Stock MLX 0.33.0 `mlx/backend/metal/scaled_dot_product_attention.cpp:2017-2023`:
/// routes vector SDPA to the 2-pass kernel when `(devc == 'd' || devc == 's') && n_keys >= 1024`
/// or `hkv < hq && n_keys >= 4096`, with `csl = do_causal && q_len > 1`.
pub fn stockShouldUseSdpa2Pass(
    devc: u8,
    hq: u32,
    hkv: u32,
    q_len: u32,
    k_len: u32,
    window_size: i32,
    do_causal: bool,
) bool {
    const csl = do_causal and q_len > 1;
    const n_keys = stockVisibleKeys(k_len, q_len, window_size, csl);
    return ((devc == 'd' or devc == 's') and n_keys >= 1024) or (hkv < hq and n_keys >= 4096);
}

/// Non-windowed convenience wrapper over `stockShouldUseSdpa2Pass`.
pub fn shouldUseMlxSdpa2Pass(info: device.DeviceInfo, hq: u32, hkv: u32, sk: u32) bool {
    return stockShouldUseSdpa2Pass(stockArchChar(info), hq, hkv, 1, sk, -1, false);
}

/// 1:1 port of Stock MLX 0.33.0 `mlx/backend/metal/scaled_dot_product_attention.cpp:862-897`:
/// 2-pass block count selected from `devc = d.get_architecture().back()`, `n_simds = gqa * qL`,
/// and `n_keys = visible_keys(N, qL, window_size, do_causal && qL > 1)`.
pub fn stockSdpa2PassBlocks(
    devc: u8,
    gqa_factor: u32,
    q_len: u32,
    k_len: u32,
    window_size: i32,
    do_causal: bool,
) u32 {
    const csl = do_causal and q_len > 1;
    const n_simds: u32 = gqa_factor * q_len;
    const n_keys: u32 = stockVisibleKeys(k_len, q_len, window_size, csl);
    if (devc == 's') {
        var b_cnt: u32 = 64;
        if (n_keys > 1024 and n_simds > 4) {
            if (n_keys <= 8192) {
                b_cnt = 128;
            } else if (n_keys <= 32768) {
                b_cnt = 256;
            } else if (n_keys <= 65536) {
                b_cnt = 512;
            } else {
                b_cnt = 1024;
            }
        }
        return b_cnt;
    } else if (devc == 'd') {
        var b_cnt: u32 = 128;
        if (n_simds <= 2 and n_keys > 8192) {
            b_cnt = 256;
        } else if (n_simds >= 6) {
            if (n_keys >= 16384 and n_keys < 65536) {
                b_cnt = 512;
            } else if (n_keys >= 65536) {
                b_cnt = 1024;
            }
        }
        return b_cnt;
    } else {
        return if (n_simds >= 4) 64 else 32;
    }
}

/// Returns true for head dimensions implemented by the exact MLX NAX split kernels.
pub fn supportsSplitNax(D: u32) bool {
    return D == 64 or D == 128 or D == 256;
}

/// Returns true for head dimensions implemented by the native NAX full kernels (`64, 128, 256`).
pub fn supportsFullNax(D: u32) bool {
    return D == 64 or D == 128 or D == 256;
}

/// Returns true for head dimensions implemented by the Stock MLX 0.33.0 BF16 NAX full kernels
/// (`64, 96, 128, 256, 512`, matching `scaled_dot_product_attention.cpp`). Scoped to the `mlx_*` owner.
pub fn supportsFullNaxMlx(D: u32) bool {
    return D == 64 or D == 96 or D == 128 or D == 256 or D == 512;
}

/// Exact match to Stock MLX `scaled_dot_product_attention.cpp:38-65` (`use_split` + `use_nax_split`)
/// for BF16 unmasked, no-sinks, non-windowed attention on NAX-capable Apple Silicon.
pub fn shouldUseSplitNaxForInfo(info: device.DeviceInfo, HQ: u32, HKV: u32, SQ: u32, SK: u32, D: u32) bool {
    if (!info.supportsNax()) return false;
    if (!supportsSplitNax(D)) return false;
    if (HKV == 0 or (HQ % HKV) != 0) return false;
    if (SQ == 0 or SQ > 8) return false;
    const gqa_factor: u64 = @as(u64, HQ / HKV);
    const rows: u64 = @as(u64, SQ) * gqa_factor;
    return rows > 32 and rows <= 128 and SK >= 128;
}

/// Device convenience wrapper over `shouldUseSplitNaxForInfo`.
pub fn shouldUseSplitNax(dev: Device, HQ: u32, HKV: u32, SQ: u32, SK: u32, D: u32) bool {
    return shouldUseSplitNaxForInfo(dev.info, HQ, HKV, SQ, SK, D);
}

fn splitNaxBlocksForTarget(target_tgs: u32, B: u32, HQ: u32, HKV: u32, SQ: u32, SK: u32) SplitNaxBlocks {
    const bk: u32 = 32;
    const bq: u32 = 16;
    const gqa_factor: u32 = if (HKV > 0) HQ / HKV else 1;
    const total_rows: u32 = gqa_factor *| SQ;
    const row_groups: u32 = @max(@as(u32, 1), ceilDiv(@max(@as(u32, 1), total_rows), bq));
    const nk: u32 = @max(@as(u32, 1), ceilDiv(@max(@as(u32, 1), SK), bk));
    const current_tgs: u32 = @max(@as(u32, 1), B *| HKV *| row_groups);
    var blocks: u32 = @max(@as(u32, 1), target_tgs / current_tgs);
    const split_blocks: u32 = ceilDiv(nk, blocks);
    blocks = ceilDiv(nk, split_blocks);
    return .{
        .blocks = blocks,
        .split_blocks = split_blocks,
    };
}

/// Exact match to Stock MLX `scaled_dot_product_attention.cpp:1017-1054` block partitioning
/// for `attention_split_nax` (`bq = 16`, `bk = 32`).
pub fn splitNaxBlocksForInfo(info: device.DeviceInfo, B: u32, HQ: u32, HKV: u32, SQ: u32, SK: u32) SplitNaxBlocks {
    return splitNaxBlocksForTarget(targetTgsForInfo(info), B, HQ, HKV, SQ, SK);
}

/// Device convenience wrapper over `splitNaxBlocksForInfo`.
pub fn splitNaxBlocks(dev: Device, B: u32, HQ: u32, HKV: u32, SQ: u32, SK: u32) SplitNaxBlocks {
    return splitNaxBlocksForInfo(dev.info, B, HQ, HKV, SQ, SK);
}

fn fullSdpaMlxNaxImpl(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    t: anytype,
    dims: op_contract.SdpaDims,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    ql_off: i32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const bq: u32 = 64;
    const bk: u32 = 32;
    const nq: u32 = ceilDiv(dims.SQ, bq);
    const nk: u32 = ceilDiv(dims.SK, bk);
    const nq_aligned: u32 = dims.SQ / bq;
    const nk_aligned: u32 = dims.SK / bk;
    const ql_rem: u32 = dims.SQ - nq_aligned * bq;
    const kl_rem: u32 = dims.SK - nk_aligned * bk;

    const sk_i32 = std.math.cast(i32, dims.SK) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, dims.SQ) orelse return Error.InvalidShape;
    const b_i32 = std.math.cast(i32, dims.B) orelse return Error.InvalidShape;
    const h_i32 = std.math.cast(i32, dims.HQ) orelse return Error.InvalidShape;
    const gqa_i32: i32 = @intCast(dims.HQ / dims.HKV);

    const params: QsMlxAttnParams = .{
        .B = b_i32,
        .H = h_i32,
        .D = @intCast(dims.D),
        .qL = sq_i32,
        .kL = sk_i32,
        .gqa_factor = gqa_i32,
        .scale = scale,
        .NQ = @intCast(nq),
        .NK = @intCast(nk),
        .NQ_aligned = @intCast(nq_aligned),
        .NK_aligned = @intCast(nk_aligned),
        .qL_rem = @intCast(ql_rem),
        .kL_rem = @intCast(kl_rem),
        .qL_off = ql_off,
        .align_Q = if (ql_rem == 0) 1 else 0,
        .align_K = if (kl_rem == 0) 1 else 0,
        .do_causal = if (is_causal) 1 else 0,
        .split_blocks = 0,
        .Q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
        .K_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
        .V_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
        .O_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };

    const fn_name_z: [:0]const u8 = switch (dims.D) {
        256 => "qs_mlx_attn_nax_dsplit_bf16_d256",
        128 => "qs_mlx_attn_nax_bf16_d128",
        64 => "qs_mlx_attn_nax_bf16_d64",
        else => return Error.UnsupportedOperation,
    };
    const wm: u32 = 4;
    const wn: u32 = if (dims.D == 256) 2 else 1;

    const pso = try getPso(dev, cache, fn_name_z, order, caller);
    try enc.bindPipeline(t, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(QsMlxAttnParams, &params, 4);
    try enc.launchThreadgroups(t, .{ nq, dims.HQ, dims.B }, .{ 32, wm, wn });
}

pub const FullSdpaNaxArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    o = 3,
};

pub const FullSdpaNaxRoute = enum {
    metal_nax,
};

pub const FullSdpaNaxDims = struct {
    sdpa: op_contract.SdpaDims,
    ql_off: i32,
};

fn fullSdpaNaxDims(
    facts: *const op_contract.Facts(FullSdpaNaxArg),
    causal_offset: u32,
) op_contract.Error!op_contract.Need(FullSdpaNaxArg, FullSdpaNaxDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.o) orelse return error.InvalidShape;

    const sd = try op_contract.sdpaDims(qf, kf, vf, of);
    const ql_off = std.math.cast(i32, causal_offset) orelse return error.InvalidShape;

    return .{
        .dims = .{
            .sdpa = sd,
            .ql_off = ql_off,
        },
        .elems = .init(.{
            .q = sd.q_elems,
            .k = sd.k_elems,
            .v = sd.k_elems,
            .o = sd.q_elems,
        }),
    };
}

/// Stock MLX `steel_attention_nax` supports symmetric `D in {64, 96, 128, 256, 512}` plus asymmetric `(96, 64)`.
pub fn supportsFullNaxMlxPair(D: u32, V_D: u32) bool {
    return (D == 96 and V_D == 64) or (D == V_D and supportsFullNaxMlx(D));
}

fn fullSdpaNaxRightAlignedDims(
    facts: *const op_contract.Facts(FullSdpaNaxArg),
    _: void,
) op_contract.Error!op_contract.Need(FullSdpaNaxArg, FullSdpaNaxDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.o) orelse return error.InvalidShape;

    const sd = try op_contract.sdpaDimsAsym(qf, kf, vf, of);
    const sk_i32 = std.math.cast(i32, sd.SK) orelse return error.InvalidShape;
    const sq_i32 = std.math.cast(i32, sd.SQ) orelse return error.InvalidShape;

    return .{
        .dims = .{
            .sdpa = sd,
            .ql_off = sk_i32 - sq_i32,
        },
        .elems = .init(.{
            .q = sd.q_elems,
            .k = sd.k_elems,
            .v = sd.v_elems,
            .o = sd.o_elems,
        }),
    };
}

const full_sdpa_nax_args: std.enums.EnumArray(FullSdpaNaxArg, op_contract.ArgContract(FullSdpaNaxRoute)) = .init(.{
    .q = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(4),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal_nax = .inner_unit }),
        .extent = .exact,
        .in_place_with = null,
    },
    .k = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(4),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = @intFromEnum(FullSdpaNaxArg.q),
        .layout = .init(.{ .metal_nax = .inner_unit }),
        .extent = .exact,
        .in_place_with = null,
    },
    .v = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(4),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = @intFromEnum(FullSdpaNaxArg.q),
        .layout = .init(.{ .metal_nax = .inner_unit }),
        .extent = .exact,
        .in_place_with = null,
    },
    .o = .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(4),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = @intFromEnum(FullSdpaNaxArg.q),
        .layout = .init(.{ .metal_nax = .inner_unit }),
        .extent = .exact,
        .in_place_with = null,
    },
});

const full_sdpa_nax_kernels: std.enums.EnumArray(FullSdpaNaxRoute, []const [:0]const u8) = .init(.{
    .metal_nax = &.{
        "qs_mlx_attn_nax_dsplit_bf16_d256",
        "qs_mlx_attn_nax_bf16_d128",
        "qs_mlx_attn_nax_bf16_d64",
        "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_",
        "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbfloat16",
        "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_",
        "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbfloat16",
        "steel_attention_bfloat16_bq64_bk32_bd96_bv64_wm4_wn1_maskbool_",
        "steel_attention_bfloat16_bq64_bk32_bd96_bv64_wm4_wn1_maskbfloat16",
        "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_",
        "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbfloat16",
        "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_",
        "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16",
        "steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_",
        "steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbfloat16",
    },
});

/// Argument contract for `fullSdpaMlxNaxWithOffset` (`packages/groups/nax/kernels/qs_mlx_nax_sdpa.metal`):
/// all four 4D BF16 tensors require `inner_unit` (`stride[3] == 1`, non-negative strides),
/// `o` is `buffer_wo` (store-only; aliasing `o` with `q`/`k`/`v` is refused).
pub const full_sdpa_nax_contract: op_contract.OpContract(
    FullSdpaNaxArg,
    FullSdpaNaxRoute,
    u32,
    FullSdpaNaxDims,
) = .{
    .args = full_sdpa_nax_args,
    .kernels = full_sdpa_nax_kernels,
    .dims = fullSdpaNaxDims,
};

/// Argument contract for right-aligned `fullSdpaMlxNax` (`qL_off = SK - SQ`).
pub const full_sdpa_nax_right_aligned_contract: op_contract.OpContract(
    FullSdpaNaxArg,
    FullSdpaNaxRoute,
    void,
    FullSdpaNaxDims,
) = .{
    .args = full_sdpa_nax_args,
    .kernels = full_sdpa_nax_kernels,
    .dims = fullSdpaNaxRightAlignedDims,
};

fn mlxNaxSdpaRoute(dev: Device) Error!FullSdpaNaxRoute {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return Error.UnsupportedOperation;
    return .metal_nax;
}

fn stockFullSdpaNaxKernelName(D: u32, V_D: u32, mask_dt: types.DType) Error![:0]const u8 {
    if (D == 96 and V_D == 64) {
        return switch (mask_dt) {
            .bool_ => "steel_attention_bfloat16_bq64_bk32_bd96_bv64_wm4_wn1_maskbool_",
            .bfloat16 => "steel_attention_bfloat16_bq64_bk32_bd96_bv64_wm4_wn1_maskbfloat16",
            else => Error.UnsupportedDType,
        };
    }
    if (D != V_D) return Error.UnsupportedOperation;
    return switch (D) {
        64 => switch (mask_dt) {
            .bool_ => "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_",
            .bfloat16 => "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbfloat16",
            else => Error.UnsupportedDType,
        },
        96 => switch (mask_dt) {
            .bool_ => "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_",
            .bfloat16 => "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbfloat16",
            else => Error.UnsupportedDType,
        },
        128 => switch (mask_dt) {
            .bool_ => "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_",
            .bfloat16 => "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbfloat16",
            else => Error.UnsupportedDType,
        },
        256 => switch (mask_dt) {
            .bool_ => "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_",
            .bfloat16 => "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16",
            else => Error.UnsupportedDType,
        },
        512 => switch (mask_dt) {
            .bool_ => "steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_",
            .bfloat16 => "steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbfloat16",
            else => Error.UnsupportedDType,
        },
        else => Error.UnsupportedOperation,
    };
}

/// 1:1 port of Stock MLX 0.33.0 `has_backing_rows` (`scaled_dot_product_attention.cpp:276-299`):
/// checks whether a 4D `[B, HKV, SK, D]` K/V view has valid backing memory (`avail_bytes` from
/// the view's start to the end of its root logical allocation) covering `padded_sk = ceil(SK/bk)*bk`
/// sequence rows without crossing into the next head/batch or past the root allocation.
pub fn tensorHasBackingRows(t: Tensor, avail_bytes: u64, padded_sk: u32) bool {
    const elem_bytes: u64 = t.dtype.byteSize();
    if (t.ndim != 4 or elem_bytes == 0 or t.strides[3] != 1 or avail_bytes == 0) return false;
    if (t.strides[0] < 0 or t.strides[1] < 0 or t.strides[2] < 0) return false;
    const b: u64 = std.math.cast(u64, t.shape[0]) orelse return false;
    const hkv: u64 = std.math.cast(u64, t.shape[1]) orelse return false;
    const sk: u64 = std.math.cast(u64, t.shape[2]) orelse return false;
    const d: u64 = std.math.cast(u64, t.shape[3]) orelse return false;
    if (b == 0 or hkv == 0 or sk == 0 or d == 0 or padded_sk < sk) return false;
    const s0: u64 = @intCast(t.strides[0]);
    const s1: u64 = @intCast(t.strides[1]);
    const s2: u64 = @intCast(t.strides[2]);
    if (s2 == 0) return false;
    const pad_span = std.math.mul(u64, padded_sk, s2) catch return false;
    if (s1 >= sk * s2) {
        if (pad_span > s1) return false;
    } else if (s2 >= hkv * s1) {
        if (b > 1 and pad_span > s0) return false;
    } else {
        return false;
    }
    const max_elem: u64 =
        (std.math.mul(u64, b - 1, s0) catch return false) +
        (std.math.mul(u64, hkv - 1, s1) catch return false) +
        (std.math.mul(u64, @as(u64, padded_sk) - 1, s2) catch return false) +
        (d - 1);
    const needed_bytes = std.math.mul(u64, max_elem + 1, elem_bytes) catch return false;
    return needed_bytes <= avail_bytes;
}

fn fullSdpaMlxNaxStockImpl(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    t: anytype,
    dims: op_contract.SdpaDims,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    mask_opt: ?Tensor,
    mask_strides: [3]i64,
    sinks_opt: ?Tensor,
    scale: f32,
    is_causal: bool,
    window_size: i32,
    k_avail_bytes: u64,
    v_avail_bytes: u64,
    ql_off: i32,
    caller: MathCaller,
) Error!void {
    if (is_causal and mask_opt != null) return Error.InvalidShape;
    if (window_size == 0 or window_size < -1) return Error.InvalidShape;
    if (sinks_opt) |sb| {
        if (sb.dtype != .bfloat16) return Error.UnsupportedDType;
        if (sb.ndim != 1 or sb.shape[0] != @as(i32, @intCast(dims.HQ)) or sb.strides[0] != 1) return Error.InvalidShape;
    }
    const bq: u32 = if (dims.D == 512) 32 else 64;
    const bk: u32 = 32;
    const nq: u32 = ceilDiv(dims.SQ, bq);
    const nk: u32 = ceilDiv(dims.SK, bk);
    const nq_aligned: u32 = dims.SQ / bq;
    const nk_aligned: u32 = dims.SK / bk;
    const ql_rem: u32 = dims.SQ - nq_aligned * bq;
    const kl_rem: u32 = dims.SK - nk_aligned * bk;

    // Stock MLX `scaled_dot_product_attention.cpp:276-299`: for causal unmasked split-d NAX
    // calls (D == 256 or 512), widen kL to a multiple of bk (`align_K = true`) whenever K and V
    // have backing rows past kL (e.g. a sliced chunked KV cache buffer).
    const is_dsplit = (dims.D == 256 or dims.D == 512);
    const padded_sk: u32 = std.math.mul(u32, nk, bk) catch return Error.InvalidShape;
    const has_backing_rows = is_dsplit and is_causal and mask_opt == null and window_size <= 0 and
        kl_rem != 0 and
        tensorHasBackingRows(k, k_avail_bytes, padded_sk) and
        tensorHasBackingRows(v, v_avail_bytes, padded_sk);
    const eff_align_k = (kl_rem == 0) or has_backing_rows;
    const eff_nk_aligned: u32 = if (has_backing_rows) nk else nk_aligned;
    const eff_kl_rem: u32 = if (has_backing_rows) 0 else kl_rem;

    const sk_i32 = std.math.cast(i32, dims.SK) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, dims.SQ) orelse return Error.InvalidShape;

    const params: StockAttnParams = .{
        .B = std.math.cast(i32, dims.B) orelse return Error.InvalidShape,
        .H = std.math.cast(i32, dims.HQ) orelse return Error.InvalidShape,
        .D = @intCast(dims.D),
        .qL = sq_i32,
        .kL = sk_i32,
        .gqa_factor = @intCast(dims.HQ / dims.HKV),
        .scale = scale,
        .NQ = @intCast(nq),
        .NK = @intCast(nk),
        .NQ_aligned = @intCast(nq_aligned),
        .NK_aligned = @intCast(eff_nk_aligned),
        .qL_rem = @intCast(ql_rem),
        .kL_rem = @intCast(eff_kl_rem),
        .qL_off = if (is_causal or window_size > 0) ql_off else 0,
        .Q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
        .K_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
        .V_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
        .O_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };

    const mask_dt: types.DType = if (mask_opt) |m| m.dtype else .bfloat16;
    const fn_name_z = try stockFullSdpaNaxKernelName(dims.D, dims.V_D, mask_dt);
    const wm: u32 = if (dims.D == 512) 2 else 4;
    const wn: u32 = if (dims.D == 512) 4 else if (dims.D == 256) 2 else 1;

    var fc: device.FnConstants = .none;
    try fc.putBool(200, ql_rem == 0);
    try fc.putBool(201, eff_align_k);
    try fc.putBool(300, mask_opt != null);
    try fc.putBool(301, is_causal);
    try fc.putBool(302, sinks_opt != null);
    try fc.putBool(303, false);
    try fc.putInt32(304, window_size);

    const pso = try cache.getOrCompileStaticFc(
        dev,
        .msl,
        STOCK_NAX_SOURCE,
        fn_name_z,
        types.resolvePrimaryMode(caller, metal_units.primaryMode(.kg_ops_mlx_steel_attention_nax)),
        &fc,
    );
    try enc.bindPipeline(t, pso);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(StockAttnParams, &params, 4);
    if (mask_opt) |m| {
        const mparams: StockAttnMaskParams = .{ .M_strides = mask_strides };
        try enc.setValue(StockAttnMaskParams, &mparams, 5);
        try enc.setTensorReadOnly(m, 6);
    }
    if (sinks_opt) |sb| {
        try enc.setTensorReadOnly(sb, 7);
    }
    try enc.launchThreadgroups(t, .{ nq, dims.HQ, dims.B }, .{ 32, wm, wn });
}

fn dispatchFullSdpaNaxMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    val: op_contract.Validated(FullSdpaNaxRoute, FullSdpaNaxDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const d = val.dims.sdpa;
    if (!supportsFullNax(d.D) or d.V_D != d.D) return Error.UnsupportedOperation;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;
    return fullSdpaMlxNaxImpl(dev, cache, enc, val.ticket(), d, q, k, v, o, scale, is_causal, val.dims.ql_off, order, caller);
}

/// Stock MLX 0.33.0 NAX full self-attention (`steel_attention_nax` for `D in {64, 96, 128}`,
/// `steel_attention_dsplit` for `D == 256`), with optional bool/bfloat16 array mask,
/// optional 1D bfloat16 sinks (FC 302, buffer 7), and optional sliding window (FC 304).
/// Always dispatches the vendored Stock MLX kernel (no D=96 special case).
pub fn fullSdpaMlxNaxStockWithOptsCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    mask_opt: ?Tensor,
    mask_strides: [3]i64,
    sinks_opt: ?Tensor,
    scale: f32,
    is_causal: bool,
    window_size: i32,
    k_avail_bytes: u64,
    v_avail_bytes: u64,
    caller: MathCaller,
) Error!void {
    if (mask_opt) |m| {
        if (m.ndim == 0 or m.strides[m.ndim - 1] != 1) return Error.InvalidShape;
    }
    const r = try mlxNaxSdpaRoute(dev);
    const facts: op_contract.Facts(FullSdpaNaxArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .o = o.facts(),
    });
    const val = try op_contract.validate(&full_sdpa_nax_right_aligned_contract, r, &facts, {});
    const d = val.dims.sdpa;
    if (!supportsFullNaxMlxPair(d.D, d.V_D)) return Error.UnsupportedOperation;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;
    switch (val.route) {
        .metal_nax => try fullSdpaMlxNaxStockImpl(dev, cache, enc, val.ticket(), d, q, k, v, o, mask_opt, mask_strides, sinks_opt, scale, is_causal, window_size, k_avail_bytes, v_avail_bytes, val.dims.ql_off, caller),
    }
}

pub fn fullSdpaMlxNaxStockCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    mask_opt: ?Tensor,
    mask_strides: [3]i64,
    scale: f32,
    is_causal: bool,
    caller: MathCaller,
) Error!void {
    return fullSdpaMlxNaxStockWithOptsCaller(dev, cache, enc, q, k, v, o, mask_opt, mask_strides, null, scale, is_causal, -1, 0, 0, caller);
}

/// Full Self-Attention NAX (`attention_nax_dsplit` for D=256; `attention_nax` for D=128, D=64)
/// with explicit `causal_offset` (`qL_off`, allowing key `k <= causal_offset + q`).
/// Called by `ops.flashSdpaPrefillBf16` (native `fast_lossless`); shares `fullSdpaMlxNaxImpl` with `fullSdpaMlxNax`.
pub fn fullSdpaMlxNaxWithOffset(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    order: MathOrder,
) Error!void {
    return fullSdpaMlxNaxWithOffsetCaller(dev, cache, enc, q, k, v, o, scale, is_causal, causal_offset, order, .native);
}

pub fn fullSdpaMlxNaxWithOffsetCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    causal_offset: u32,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try mlxNaxSdpaRoute(dev);
    const facts: op_contract.Facts(FullSdpaNaxArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .o = o.facts(),
    });
    const val = try op_contract.validate(&full_sdpa_nax_contract, r, &facts, causal_offset);
    switch (val.route) {
        .metal_nax => try dispatchFullSdpaNaxMetal(dev, cache, enc, q, k, v, o, scale, is_causal, val, order, caller),
    }
}

/// Full Self-Attention NAX (`attention_nax_dsplit` for D=256; `attention_nax` for D=128, D=64).
/// Supports arbitrary strided Q/K/V/O with `stride[3] == 1` (including contiguous `[B, H, qL, D]`
/// output and strided KV cache views), using right-aligned causal offset `SK - SQ`.
pub fn fullSdpaMlxNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    order: MathOrder,
) Error!void {
    return fullSdpaMlxNaxWithCaller(dev, cache, enc, q, k, v, o, scale, is_causal, order, .native);
}

fn fullSdpaMlxNaxWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try mlxNaxSdpaRoute(dev);
    const facts: op_contract.Facts(FullSdpaNaxArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .o = o.facts(),
    });
    const val = try op_contract.validate(&full_sdpa_nax_right_aligned_contract, r, &facts, {});
    switch (val.route) {
        .metal_nax => try dispatchFullSdpaNaxMetal(dev, cache, enc, q, k, v, o, scale, is_causal, val, order, caller),
    }
}

pub const SplitSdpaNaxArg = enum(u8) {
    q = 0,
    k = 1,
    v = 2,
    partials = 3,
    sums = 4,
    maxs = 5,
    o = 6,
};

pub const SplitSdpaNaxRoute = enum(u8) {
    metal_nax = 0,
};

pub const SplitSdpaNaxDims = struct {
    sdpa: op_contract.SdpaDims,
    blocks: u32,
    split_blocks: u32,
    grid_x: u32,
    ql_off: i32,
};

fn splitSdpaNaxDims(
    facts: *const op_contract.Facts(SplitSdpaNaxArg),
    info: device.DeviceInfo,
) op_contract.Error!op_contract.Need(SplitSdpaNaxArg, SplitSdpaNaxDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const of = facts.get(.o) orelse return error.InvalidShape;

    const sd = try op_contract.sdpaDims(qf, kf, vf, of);
    const sk_i32 = std.math.cast(i32, sd.SK) orelse return error.InvalidShape;
    const sq_i32 = std.math.cast(i32, sd.SQ) orelse return error.InvalidShape;
    const sb = splitNaxBlocksForTarget(targetTgsForInfo(info), sd.B, sd.HQ, sd.HKV, sd.SQ, sd.SK);

    const bq: u32 = 16;
    const gqa_factor: u32 = sd.HQ / sd.HKV;
    const gqa_sq = std.math.mul(u32, gqa_factor, sd.SQ) catch return error.InvalidShape;
    const row_groups: u32 = ceilDiv(gqa_sq, bq);
    const grid_x = std.math.mul(u32, sb.blocks, row_groups) catch return error.InvalidShape;

    const b_hq = try op_contract.checkedMulU64(sd.B, sd.HQ);
    const total_rows = try op_contract.checkedMulU64(b_hq, sd.SQ);
    const sm_needed = try op_contract.checkedMulU64(total_rows, sb.blocks);
    const p_needed = try op_contract.checkedMulU64(sm_needed, sd.D);

    return .{
        .dims = .{
            .sdpa = sd,
            .blocks = sb.blocks,
            .split_blocks = sb.split_blocks,
            .grid_x = grid_x,
            .ql_off = sk_i32 - sq_i32,
        },
        .elems = .init(.{
            .q = sd.q_elems,
            .k = sd.k_elems,
            .v = sd.k_elems,
            .partials = p_needed,
            .sums = sm_needed,
            .maxs = sm_needed,
            .o = sd.q_elems,
        }),
    };
}

/// Argument contract for `splitSdpaMlxNax`:
/// 4D BF16 `inner_unit` Q/K/V/O plus row-contiguous F32 `at_least` scratch (`partials`, `sums`, `maxs`).
pub const split_sdpa_nax_contract: op_contract.OpContract(
    SplitSdpaNaxArg,
    SplitSdpaNaxRoute,
    device.DeviceInfo,
    SplitSdpaNaxDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal_nax = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SplitSdpaNaxArg.q),
            .layout = .init(.{ .metal_nax = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SplitSdpaNaxArg.q),
            .layout = .init(.{ .metal_nax = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
        .partials = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal_nax = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .sums = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal_nax = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .maxs = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal_nax = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .o = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = @intFromEnum(SplitSdpaNaxArg.q),
            .layout = .init(.{ .metal_nax = .inner_unit }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal_nax = &.{
            "qs_mlx_attn_split_nax_bf16_d256",
            "qs_mlx_attn_split_nax_bf16_d128",
            "qs_mlx_attn_split_nax_bf16_d64",
            "qs_mlx_sdpa_split_reduce_bf16_d256",
            "qs_mlx_sdpa_split_reduce_bf16_d128",
            "qs_mlx_sdpa_split_reduce_bf16_d64",
        },
    }),
    .dims = splitSdpaNaxDims,
};

fn splitSdpaNaxRoute(dev: Device) Error!SplitSdpaNaxRoute {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return Error.UnsupportedOperation;
    return .metal_nax;
}

fn dispatchSplitSdpaNaxMetal(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partials: Tensor,
    sums: Tensor,
    maxs: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    val: op_contract.Validated(SplitSdpaNaxRoute, SplitSdpaNaxDims),
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const dims = val.dims.sdpa;
    if (!supportsSplitNax(dims.D)) return Error.UnsupportedOperation;
    if (dims.B == 0 or dims.HQ == 0 or dims.SQ == 0 or dims.SK == 0) return;

    const bk: u32 = 32;
    const gqa_factor: u32 = dims.HQ / dims.HKV;
    const nk: u32 = ceilDiv(dims.SK, bk);
    const nk_aligned: u32 = dims.SK / bk;
    const kl_rem: u32 = dims.SK - nk_aligned * bk;

    const sk_i32: i32 = @intCast(dims.SK);
    const sq_i32: i32 = @intCast(dims.SQ);

    const params: QsMlxAttnParams = .{
        .B = std.math.cast(i32, dims.B) orelse return Error.InvalidShape,
        .H = std.math.cast(i32, dims.HQ) orelse return Error.InvalidShape,
        .D = @intCast(dims.D),
        .qL = sq_i32,
        .kL = sk_i32,
        .gqa_factor = @intCast(gqa_factor),
        .scale = scale,
        .NQ = 1,
        .NK = @intCast(nk),
        .NQ_aligned = 0,
        .NK_aligned = @intCast(nk_aligned),
        .qL_rem = sq_i32,
        .kL_rem = @intCast(kl_rem),
        .qL_off = val.dims.ql_off,
        .align_Q = 0,
        .align_K = if (kl_rem == 0) 1 else 0,
        .do_causal = if (is_causal) 1 else 0,
        .split_blocks = @intCast(val.dims.split_blocks),
        .Q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
        .K_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
        .V_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
        .O_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };

    const split_fn_z: [:0]const u8 = switch (dims.D) {
        256 => "qs_mlx_attn_split_nax_bf16_d256",
        128 => "qs_mlx_attn_split_nax_bf16_d128",
        64 => "qs_mlx_attn_split_nax_bf16_d64",
        else => return Error.UnsupportedOperation,
    };
    const reduce_fn_z: [:0]const u8 = switch (dims.D) {
        256 => "qs_mlx_sdpa_split_reduce_bf16_d256",
        128 => "qs_mlx_sdpa_split_reduce_bf16_d128",
        64 => "qs_mlx_sdpa_split_reduce_bf16_d64",
        else => return Error.UnsupportedOperation,
    };
    const wn: u32 = if (dims.D == 256) 2 else 1;

    const ticket = val.ticket();
    const pso1 = try getPso(dev, cache, split_fn_z, order, caller);
    try enc.bindPipeline(ticket, pso1);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(partials, 3);
    try enc.setTensor(sums, 4);
    try enc.setTensor(maxs, 5);
    try enc.setValue(QsMlxAttnParams, &params, 6);
    try enc.launchThreadgroups(ticket, .{ val.dims.grid_x, dims.HKV, dims.B }, .{ 32, wn, 1 });

    // During ReplayGraph capture (`enc.recorder != null`), `replay.zig` tracks buffer-level RAW
    // dependencies on `partials`, `sums`, and `maxs` (written by pass 1, read by pass 2) and
    // inserts only the local pass1 -> pass2 edge instead of a full-graph fence.
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    const rparams: QsMlxSplitReduceParams = .{
        .blocks = @intCast(val.dims.blocks),
        .out_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };
    const pso2 = try getPso(dev, cache, reduce_fn_z, order, caller);
    try enc.bindPipeline(ticket, pso2);
    try enc.setTensorReadOnly(partials, 0);
    try enc.setTensorReadOnly(sums, 1);
    try enc.setTensorReadOnly(maxs, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(QsMlxSplitReduceParams, &rparams, 4);
    try enc.launchThreadgroups(ticket, .{ dims.SQ, dims.HQ, dims.B }, .{ 32, 1, 1 });
}

/// Split-KV NAX Attention (`attention_split_nax` + `sdpa_split_reduce` for D=64, D=128, D=256).
/// Scratch tensor requirements (row-contiguous `float32`):
///   - `partials`: at least `B * HQ * SQ * blocks * D` elements (canonical shape `[B, HQ, SQ, blocks, D]`)
///   - `sums`:     at least `B * HQ * SQ * blocks` elements     (canonical shape `[B, HQ, SQ, blocks]`)
///   - `maxs`:     at least `B * HQ * SQ * blocks` elements     (canonical shape `[B, HQ, SQ, blocks]`)
/// where `blocks = splitNaxBlocks(dev, B, HQ, HKV, SQ, SK).blocks`.
pub fn splitSdpaMlxNax(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partials: Tensor,
    sums: Tensor,
    maxs: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    order: MathOrder,
) Error!void {
    return splitSdpaMlxNaxWithCaller(dev, cache, enc, q, k, v, partials, sums, maxs, o, scale, is_causal, order, .native);
}

pub fn splitSdpaMlxNaxWithCaller(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    partials: Tensor,
    sums: Tensor,
    maxs: Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    order: MathOrder,
    caller: MathCaller,
) Error!void {
    const r = try splitSdpaNaxRoute(dev);
    const facts: op_contract.Facts(SplitSdpaNaxArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .partials = partials.facts(),
        .sums = sums.facts(),
        .maxs = maxs.facts(),
        .o = o.facts(),
    });
    const val = try op_contract.validate(&split_sdpa_nax_contract, r, &facts, dev.info);
    switch (val.route) {
        .metal_nax => try dispatchSplitSdpaNaxMetal(dev, cache, enc, q, k, v, partials, sums, maxs, o, scale, is_causal, val, order, caller),
    }
}

/// `mlx_*` C-ABI entrypoints selecting `.mlx_stock` via `MathCaller.mlx_abi` (`#562` D1 / `#919`).
pub const mlx_abi = struct {
    pub fn fullSdpaMlxNax(dev: Device, cache: *PipelineCache, enc: *Encoder, q: Tensor, k: Tensor, v: Tensor, o: Tensor, scale: f32, is_causal: bool, order: MathOrder) Error!void {
        return fullSdpaMlxNaxWithCaller(dev, cache, enc, q, k, v, o, scale, is_causal, order, .mlx_abi);
    }
    pub fn fullSdpaMlxNaxStock(dev: Device, cache: *PipelineCache, enc: *Encoder, q: Tensor, k: Tensor, v: Tensor, o: Tensor, mask_opt: ?Tensor, mask_strides: [3]i64, scale: f32, is_causal: bool) Error!void {
        return fullSdpaMlxNaxStockWithOptsCaller(dev, cache, enc, q, k, v, o, mask_opt, mask_strides, null, scale, is_causal, -1, 0, 0, .mlx_abi);
    }
    pub fn fullSdpaMlxNaxStockWithOpts(dev: Device, cache: *PipelineCache, enc: *Encoder, q: Tensor, k: Tensor, v: Tensor, o: Tensor, mask_opt: ?Tensor, mask_strides: [3]i64, sinks_opt: ?Tensor, scale: f32, is_causal: bool, window_size: i32, k_avail_bytes: u64, v_avail_bytes: u64) Error!void {
        return fullSdpaMlxNaxStockWithOptsCaller(dev, cache, enc, q, k, v, o, mask_opt, mask_strides, sinks_opt, scale, is_causal, window_size, k_avail_bytes, v_avail_bytes, .mlx_abi);
    }
    pub fn splitSdpaMlxNax(dev: Device, cache: *PipelineCache, enc: *Encoder, q: Tensor, k: Tensor, v: Tensor, partials: Tensor, sums: Tensor, maxs: Tensor, o: Tensor, scale: f32, is_causal: bool, order: MathOrder) Error!void {
        return splitSdpaMlxNaxWithCaller(dev, cache, enc, q, k, v, partials, sums, maxs, o, scale, is_causal, order, .mlx_abi);
    }
};
