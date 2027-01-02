//! Single-Owner Stock MLX 0.33.0 SDPA Chooser, Scratch Sizer, and Metal Dispatchers
//! (`#1302`, `#1345`, `#1356`, `#1369`, `#579`, `#1484`).
//!
//! Architecture:
//!   This module is the single owner of Stock MLX 0.33.0 SDPA routing (`plan`, plus pure
//!   inspection helpers matching `mlx/backend/metal/scaled_dot_product_attention.cpp`),
//!   scratch sizing (`scratch`), and `op_contract`-validated Metal dispatch (`dispatchFused`
//!   and specialized entrypoints) across all three float dtypes (`float16`, `bfloat16`, `float32`),
//!   targeting verbatim vendored Stock MLX 0.33.0 headers in `packages/mlx_stock_metal/`:
//!     - `sdpa_vector.h` (`sdpa_vector`, `sdpa_vector_2pass_1`, `sdpa_vector_2pass_1_gqa`,
//!       `sdpa_vector_2pass_2`, `sdpa_split_reduce`)
//!     - `steel/attn/kernels/steel_attention_nax.h` (`attention_nax`, `attention_nax_dsplit`,
//!       `attention_split_nax`)
//!     - `steel/attn/kernels/steel_attention.h` (`attention`, `attention_split` — non-NAX Metal 3.2)
//!
//! Pipeline math mode is owned by `types.resolvePrimaryMode(caller, metal_units.primaryMode(unit_id))`
//! (resolves to `.mlx_stock` for the single-copy vendored Stock MLX units, matching Stock MLX's `-fno-fast-math` AOT build).

const std = @import("std");
const op_contract = @import("op_contract");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const types = qs.types;
const device = qs.device;
const encoder = qs.encoder;
const ops = @import("ops.zig");
const metal_units = @import("metal_units");
const precompiled_catalog = catalog.precompiled_catalog;

const Error = types.Error;
const Tensor = types.Tensor;
const Device = device.Device;
const MathCaller = types.MathCaller;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const ceilDiv = types.ceilDiv;

// ══════════════════════════════════════════════════════════════════════════════
// Single-Owner Stock MLX 0.33.0 SDPA Routing & Launch Planning
// ══════════════════════════════════════════════════════════════════════════════

/// Pure Stock MLX v0.33.0 SDPA shape/dtype input for the 1-to-1 decision functions
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp`).
pub const StockSdpaShape = struct {
    B: u32,
    H: u32,
    kvH: u32,
    qL: u32,
    kL: u32,
    D: u32,
    V_D: u32,
    dtype: types.DType,
};

/// Pure Stock MLX v0.33.0 kernel choice (independent of which kernels Quicksilver has vendored).
pub const StockSdpaChoice = enum(u8) {
    unfused = 0,
    split_nax = 1,
    split_metal = 2,
    vector_2pass = 3,
    vector = 4,
    full_nax = 5,
    full_steel = 6,
    full_blocked_d512 = 7,
    full_nax_pad96 = 8,
    pub fn unavailableMessage(self: StockSdpaChoice) []const u8 {
        return switch (self) {
            .unfused => "MLX chose unfused, not available",
            .split_nax => "MLX chose split_nax, not available",
            .split_metal => "MLX chose split_metal, not available",
            .vector_2pass => "MLX chose vector_2pass, not available",
            .vector => "MLX chose vector, not available",
            .full_nax => "MLX chose full_nax, not available",
            .full_steel => "MLX chose full_steel, not available",
            .full_blocked_d512 => "MLX chose full_blocked_d512, not available",
            .full_nax_pad96 => "MLX chose full_nax_pad96, not available",
        };
    }
};

var g_sdpa_stock_unavailable_counts: [@typeInfo(StockSdpaChoice).@"enum".field_names.len]std.atomic.Value(u64) =
    @splat(std.atomic.Value(u64).init(0));

/// Number of times Stock MLX SDPA observed an unavailable kernel choice.
pub fn sdpaStockUnavailableCount(choice: StockSdpaChoice) u64 {
    return g_sdpa_stock_unavailable_counts[@backingInt(choice)].load(.monotonic);
}

/// Resets unavailable choice counters (intended for unit/contract tests).
pub fn resetSdpaStockUnavailableCounts() void {
    for (&g_sdpa_stock_unavailable_counts) |*c| c.store(0, .monotonic);
}

/// Records that Stock MLX chose `choice` on a path where that kernel is not available.
pub fn recordSdpaStockUnavailable(choice: StockSdpaChoice) void {
    _ = g_sdpa_stock_unavailable_counts[@backingInt(choice)].fetchAdd(1, .monotonic);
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

inline fn stockShouldUseSdpa2PassFromVisible(devc: u8, hq: u32, hkv: u32, n_keys: u32) bool {
    return ((devc == 'd' or devc == 's') and n_keys >= 1024) or (hkv < hq and n_keys >= 4096);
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
    return stockShouldUseSdpa2PassFromVisible(devc, hq, hkv, n_keys);
}

inline fn stockSdpa2PassBlocksFromVisible(devc: u8, gqa_factor: u32, q_len: u32, n_keys: u32) u32 {
    const n_simds: u32 = gqa_factor * q_len;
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
    const n_keys: u32 = stockVisibleKeys(k_len, q_len, window_size, csl);
    return stockSdpa2PassBlocksFromVisible(devc, gqa_factor, q_len, n_keys);
}

/// Lazy 2-pass block calculation used only when a `.vector_1pass` pipeline reports
/// `maxTotalThreadsPerThreadgroup < 1024` (`scaled_dot_product_attention.cpp:787-789, 2024-2026`).
pub fn fallback2PassBlocks(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    is_causal: bool,
    window_size: i32,
) u32 {
    const gqa: u32 = if (shape.kvH > 0) shape.H / shape.kvH else 1;
    return stockSdpa2PassBlocks(stockArchChar(info), gqa, shape.qL, shape.kL, window_size, is_causal);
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

inline fn useBlockedD512Core(
    is_metal_gpu: bool,
    nax: bool,
    shape: StockSdpaShape,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
) bool {
    return is_metal_gpu and !nax and
        window_size <= 0 and (shape.dtype == .float16 or shape.dtype == .bfloat16) and
        shape.D == 512 and shape.V_D == 512 and shape.qL >= 1024 and
        shape.qL <= shape.kL and do_causal and !has_arr_mask and !has_sinks and
        !output_logsumexp;
}

inline fn useNaxSplitCore(nax: bool, D: u32, dtype: types.DType, enable_tf32: bool) bool {
    return nax and (D % 32 == 0) and (enable_tf32 or dtype != .float32);
}

inline fn useSplitCore(
    is_metal_gpu: bool,
    arch_gen: u32,
    shape: StockSdpaShape,
    gqa: u64,
    is_nax_split: bool,
    has_arr_mask: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
) bool {
    if (!is_metal_gpu) return false;
    const D = shape.D;
    const supported_head_dim = shape.V_D == D and
        (D == 64 or D == 72 or D == 80 or D == 96 or D == 128 or D == 192 or D == 256);
    const max_vector_rows: u64 = if (arch_gen < 15) 8 else 32;
    const rows: u64 = @as(u64, shape.qL) * gqa;
    return supported_head_dim and shape.qL <= 8 and rows > max_vector_rows and rows <= 128 and
        (is_nax_split or shape.kvH > 1) and
        shape.kL >= 128 and !has_arr_mask and !has_sinks and window_size <= 0 and !output_logsumexp;
}

inline fn forceFusedRefusalReasonCore(
    is_metal_gpu: bool,
    nax: bool,
    shape: StockSdpaShape,
    gqa: u64,
    has_split_kernel: bool,
    has_mask: bool,
    has_arr_mask: bool,
    do_causal: bool,
    window_size: i32,
    output_logsumexp: bool,
    enable_tf32: bool,
) ?[]const u8 {
    if (!is_metal_gpu) {
        return "[scaled_dot_product_attention] Fused attention kernels require a GPU stream.";
    }
    if (window_size > 0 and shape.qL > 8 and shape.qL > shape.kL) {
        return "[scaled_dot_product_attention] Windowed fused attention requires the query sequence to be no longer than the key sequence.";
    }
    if (output_logsumexp and window_size > 0) {
        return "[scaled_dot_product_attention] force_fused=True does not support output_logsumexp with window_size.";
    }
    if (output_logsumexp and has_arr_mask) {
        return "[scaled_dot_product_attention] force_fused=True does not support output_logsumexp with array masks.";
    }

    const value_head_dim = shape.V_D;
    const query_head_dim = shape.D;
    const query_sequence_length = shape.qL;
    const key_sequence_length = shape.kL;

    if (query_sequence_length > 8) {
        const supports_d512 = nax and (enable_tf32 or shape.dtype != .float32);
        const asymmetric = query_head_dim == 96 and value_head_dim == 64;
        const supported_head_dim = asymmetric or
            (query_head_dim == value_head_dim and
                (query_head_dim == 64 or query_head_dim == 72 or
                    query_head_dim == 80 or query_head_dim == 96 or
                    query_head_dim == 128 or query_head_dim == 192 or
                    query_head_dim == 256 or (query_head_dim == 512 and supports_d512)));
        if (!supported_head_dim) {
            return "[scaled_dot_product_attention] Fused full attention only supports head dims 64, 72, 80, 96, 128, 192, 256, or 512 (on NAX).";
        }
        if (has_mask and !has_arr_mask and !(query_sequence_length <= key_sequence_length and do_causal)) {
            return "[scaled_dot_product_attention] Causal fused attention requires the query sequence to be no longer than the key sequence.";
        }
    } else {
        const supported_head_dim =
            (query_head_dim == value_head_dim and
                (query_head_dim == 64 or query_head_dim == 96 or
                    query_head_dim == 128 or query_head_dim == 192 or
                    query_head_dim == 256 or query_head_dim == 512)) or
            (query_head_dim == 192 and value_head_dim == 128) or
            (query_head_dim == 96 and value_head_dim == 64);
        if (!supported_head_dim) {
            return "[scaled_dot_product_attention] Fused vector attention only supports head dims 64, 96, 128, 192, 256, or 512.";
        }
        if (query_sequence_length > key_sequence_length) {
            return "[scaled_dot_product_attention] Fused vector attention requires the query sequence to be no longer than the key sequence.";
        }
        if (!has_split_kernel and @as(u64, query_sequence_length) * gqa > 32) {
            return "[scaled_dot_product_attention] Fused vector attention requires query sequence length times GQA factor to be at most 32.";
        }
        if (query_head_dim == 512) {
            const min_key_sequence_length: u32 = 1024;
            if (query_sequence_length != 1) {
                return "[scaled_dot_product_attention] Fused vector attention for head dim 512 requires query sequence length 1.";
            }
            if (gqa != 8) {
                return "[scaled_dot_product_attention] Fused vector attention for head dim 512 requires GQA factor 8.";
            }
            if (has_arr_mask) {
                return "[scaled_dot_product_attention] Fused vector attention for head dim 512 does not support array masks.";
            }
            if (key_sequence_length < min_key_sequence_length) {
                return "[scaled_dot_product_attention] Fused vector attention for head dim 512 requires at least 1024 keys.";
            }
        }
    }
    return null;
}

inline fn useFallbackCore(
    nax: bool,
    shape: StockSdpaShape,
    bh: u64,
    gqa: u64,
    has_fused: bool,
    blocked_d512: bool,
    has_arr_mask: bool,
    do_causal: bool,
    output_logsumexp: bool,
    enable_tf32: bool,
) bool {
    if (blocked_d512) return false;
    if (!has_fused) return true;
    if (output_logsumexp) return false;

    const query_sequence_length = shape.qL;
    const query_head_dim = shape.D;
    const value_head_dim = shape.V_D;

    // Use headdim-split kernel when NAX is enabled and there are enough query blocks.
    if (nax and (enable_tf32 or shape.dtype != .float32) and
        (query_head_dim == 256 or query_head_dim == 512) and
        (do_causal or has_arr_mask))
    {
        if (query_head_dim == 256 and query_sequence_length >= 1024) {
            return false;
        }
        if (query_head_dim == 256 and
            (shape.dtype == .float16 or shape.dtype == .bfloat16) and
            query_sequence_length >= 512 and bh >= 8)
        {
            return false;
        }
        const query_blocks: u64 = bh * @as(u64, ceilDiv(query_sequence_length, 32));
        if (query_head_dim == 512 and query_sequence_length >= 1024 and query_blocks >= 1024) {
            return false;
        }
    }

    if (!nax and (shape.dtype == .float16 or shape.dtype == .bfloat16) and do_causal and
        query_head_dim == 256 and query_sequence_length >= 2048 and
        query_sequence_length == shape.kL)
    {
        return false;
    }

    // Full attention:
    if (query_sequence_length > 8) {
        return query_head_dim == 192 or query_head_dim == 256 or query_head_dim == 512;
    }
    // Split attention:
    const rows: u64 = @as(u64, query_sequence_length) * gqa;
    if (rows > 32 and rows <= 128) {
        return false;
    }
    // Vector attention:
    return query_head_dim == value_head_dim and query_head_dim == 192;
}

/// 1-to-1 port of Stock MLX v0.33.0 `use_blocked_d512`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:21-36`).
pub fn use_blocked_d512(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
) bool {
    const is_metal_gpu = info.backend == .metal;
    return useBlockedD512Core(is_metal_gpu, is_metal_gpu and info.supportsNax(), shape, has_arr_mask, do_causal, has_sinks, window_size, output_logsumexp);
}

/// 1-to-1 port of Stock MLX v0.33.0 `use_nax_split`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:38-41`).
pub fn use_nax_split(info: device.DeviceInfo, D: u32, dtype: types.DType, enable_tf32: bool) bool {
    return useNaxSplitCore(info.backend == .metal and info.supportsNax(), D, dtype, enable_tf32);
}

/// 1-to-1 port of Stock MLX v0.33.0 `use_split`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:45-68`).
pub fn use_split(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_arr_mask: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
    enable_tf32: bool,
) bool {
    if (info.backend != .metal) return false;
    if (shape.kvH == 0 or (shape.H % shape.kvH) != 0) return false;
    const gqa: u64 = @as(u64, shape.H / shape.kvH);
    const is_nax_split = useNaxSplitCore(info.supportsNax(), shape.D, shape.dtype, enable_tf32);
    return useSplitCore(true, info.gpuArchGen(), shape, gqa, is_nax_split, has_arr_mask, has_sinks, window_size, output_logsumexp);
}

/// 1-to-1 port of Stock MLX v0.33.0 `has_fused_kernel`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:1173-1305`).
pub fn forceFusedRefusalReason(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_mask: bool,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
    enable_tf32: bool,
) ?[]const u8 {
    if (info.backend != .metal) {
        return "[scaled_dot_product_attention] Fused attention kernels require a GPU stream.";
    }
    if (shape.kvH == 0 or (shape.H % shape.kvH) != 0) {
        return "[scaled_dot_product_attention] force_fused=True requires valid GQA head counts.";
    }
    const gqa: u64 = @as(u64, shape.H / shape.kvH);
    const nax = info.supportsNax();
    const is_nax_split = useNaxSplitCore(nax, shape.D, shape.dtype, enable_tf32);
    const is_split = useSplitCore(true, info.gpuArchGen(), shape, gqa, is_nax_split, has_arr_mask, has_sinks, window_size, output_logsumexp);
    return forceFusedRefusalReasonCore(true, nax, shape, gqa, is_split, has_mask, has_arr_mask, do_causal, window_size, output_logsumexp, enable_tf32);
}

/// Pure predicate over `forceFusedRefusalReason`.
pub fn has_fused_kernel(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_mask: bool,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
    enable_tf32: bool,
) bool {
    return forceFusedRefusalReason(info, shape, has_mask, has_arr_mask, do_causal, has_sinks, window_size, output_logsumexp, enable_tf32) == null;
}

/// 1-to-1 port of Stock MLX v0.33.0 `ScaledDotProductAttention::use_fallback`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:1674-1776`).
pub fn use_fallback(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_mask: bool,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    is_training: bool,
    output_logsumexp: bool,
    force_fused: bool,
    enable_tf32: bool,
) bool {
    _ = is_training;
    if (force_fused) return false;
    const is_metal_gpu = info.backend == .metal;
    const nax = is_metal_gpu and info.supportsNax();
    const blocked_d512 = useBlockedD512Core(is_metal_gpu, nax, shape, has_arr_mask, do_causal, has_sinks, window_size, output_logsumexp);
    if (blocked_d512) return false;
    if (!is_metal_gpu or shape.kvH == 0 or (shape.H % shape.kvH) != 0) return true;
    const gqa: u64 = @as(u64, shape.H / shape.kvH);
    const is_nax_split = useNaxSplitCore(nax, shape.D, shape.dtype, enable_tf32);
    const is_split = useSplitCore(true, info.gpuArchGen(), shape, gqa, is_nax_split, has_arr_mask, has_sinks, window_size, output_logsumexp);
    const has_fused = forceFusedRefusalReasonCore(true, nax, shape, gqa, is_split, has_mask, has_arr_mask, do_causal, window_size, output_logsumexp, enable_tf32) == null;
    const bh: u64 = @as(u64, shape.B) * @as(u64, shape.H);
    return useFallbackCore(nax, shape, bh, gqa, has_fused, false, has_arr_mask, do_causal, output_logsumexp, enable_tf32);
}

/// Pure Stock MLX v0.33.0 kernel choice (`scaled_dot_product_attention.cpp:1674-1975`).
/// Never inspects Quicksilver's vendored kernel set.
pub fn stockSdpaChoice(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    has_mask: bool,
    has_arr_mask: bool,
    do_causal: bool,
    has_sinks: bool,
    window_size: i32,
    output_logsumexp: bool,
    force_fused: bool,
    enable_tf32: bool,
) StockSdpaChoice {
    const is_metal_gpu = info.backend == .metal;
    const nax = is_metal_gpu and info.supportsNax();
    const valid_gqa = shape.kvH != 0 and (shape.H % shape.kvH) == 0;
    const gqa: u64 = if (valid_gqa) @as(u64, shape.H / shape.kvH) else 0;
    const is_nax_split = useNaxSplitCore(nax, shape.D, shape.dtype, enable_tf32);
    const is_split = valid_gqa and useSplitCore(is_metal_gpu, info.gpuArchGen(), shape, gqa, is_nax_split, has_arr_mask, has_sinks, window_size, output_logsumexp);
    const fused_ok = valid_gqa and forceFusedRefusalReasonCore(is_metal_gpu, nax, shape, gqa, is_split, has_mask, has_arr_mask, do_causal, window_size, output_logsumexp, enable_tf32) == null;
    const blocked_d512 = useBlockedD512Core(is_metal_gpu, nax, shape, has_arr_mask, do_causal, has_sinks, window_size, output_logsumexp);
    const bh: u64 = @as(u64, shape.B) * @as(u64, shape.H);
    const sq_sk: u64 = @as(u64, shape.qL) * @as(u64, shape.kL);
    const scores_elems_fits = blk: {
        const total = std.math.mul(u64, bh, sq_sk) catch break :blk false;
        break :blk total <= std.math.maxInt(u32);
    };
    const must_fuse_large_scores = !scores_elems_fits and fused_ok;
    if (!force_fused and !must_fuse_large_scores and useFallbackCore(nax, shape, bh, gqa, fused_ok, blocked_d512, has_arr_mask, do_causal, output_logsumexp, enable_tf32)) {
        return .unfused;
    }
    if (is_split) {
        return if (is_nax_split) .split_nax else .split_metal;
    }
    if (shape.qL <= 8) {
        const devc = stockArchChar(info);
        if (stockShouldUseSdpa2Pass(devc, shape.H, shape.kvH, shape.qL, shape.kL, window_size, do_causal)) {
            return .vector_2pass;
        }
        return .vector;
    }
    if (blocked_d512) {
        return .full_blocked_d512;
    }
    if (nax and
        (shape.D == 64 or shape.D == 96 or shape.D == 128 or shape.D == 256 or shape.D == 512) and
        (enable_tf32 or shape.dtype != .float32))
    {
        return .full_nax;
    }
    const pad_default = shape.qL >= 512 and shape.kL >= 512 and !do_causal and !has_arr_mask and !has_sinks;
    if ((shape.D == 72 or shape.D == 80) and !output_logsumexp and nax and
        (shape.dtype == .float16 or shape.dtype == .bfloat16) and pad_default)
    {
        return .full_nax_pad96;
    }
    return .full_steel;
}

pub const SplitNaxParams = struct {
    blocks: u32,
    split_blocks: u32,
    row_groups: u32,
    bk: u32,
    wn: u32,
};

pub const SplitSteelParams = struct {
    blocks: u32,
    split_blocks: u32,
    row_groups: u32,
    bq: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

pub const FullNaxParams = struct {
    bq: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    dsplit: bool,
};

pub const FullSteelParams = struct {
    bq: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

pub fn supportsSteelHeadDim(D: u32) bool {
    return switch (D) {
        64, 72, 80, 96, 128, 192, 256 => true,
        else => false,
    };
}

pub fn supportsSteelFullDims(D: u32, V_D: u32) bool {
    return (D == 96 and V_D == 64) or (D == V_D and supportsSteelHeadDim(D));
}

pub fn supportsVectorDims(D: u32, V_D: u32) bool {
    if ((D == 96 and V_D == 64) or (D == 192 and V_D == 128)) return true;
    if (D != V_D) return false;
    return switch (D) {
        64, 96, 128, 192, 256, 512 => true,
        else => false,
    };
}

pub fn supportsNaxFullDims(D: u32, V_D: u32) bool {
    if (D == 96 and V_D == 64) return true;
    if (D != V_D) return false;
    return switch (D) {
        64, 96, 128, 256, 512 => true,
        else => false,
    };
}

pub fn supportsSplitNaxDims(D: u32, V_D: u32) bool {
    if (D != V_D) return false;
    return switch (D) {
        64, 96, 128, 192, 256 => true,
        else => false,
    };
}

/// Single owner of NAX Stock MLX 0.33.0 `attention_split_nax` (`split_nax`) block partitioning
/// (`scaled_dot_product_attention.cpp:1017-1054`, `bq = 16`, `bk = 32`).
pub fn planSplitNax(info: device.DeviceInfo, B: u32, HQ: u32, HKV: u32, SQ: u32, SK: u32, D: u32) SplitNaxParams {
    const bq: u32 = 16;
    const bk: u32 = 32;
    const wn: u32 = if (D == 256) 2 else 1;
    const target_tgs: u32 = targetTgsForInfo(info);
    const gqa: u32 = if (HKV > 0) HQ / HKV else 1;
    const total_rows: u32 = gqa *| SQ;
    const row_groups: u32 = @max(@as(u32, 1), ceilDiv(@max(@as(u32, 1), total_rows), bq));
    const nk: u32 = @max(@as(u32, 1), ceilDiv(@max(@as(u32, 1), SK), bk));
    const current_tgs: u32 = @max(@as(u32, 1), B *| HKV *| row_groups);
    const blocks0: u32 = @max(@as(u32, 1), target_tgs / current_tgs);
    const split_blocks: u32 = ceilDiv(nk, blocks0);
    const blocks: u32 = ceilDiv(nk, split_blocks);
    return .{
        .blocks = blocks,
        .split_blocks = split_blocks,
        .row_groups = row_groups,
        .bk = bk,
        .wn = wn,
    };
}

/// Single owner of non-NAX Stock MLX 0.33.0 `attention` (`full_steel`) tile parameters.
pub fn planFullSteel(info: device.DeviceInfo, dt: types.DType, D: u32, V_D: u32) ?FullSteelParams {
    if (!supportsSteelFullDims(D, V_D)) return null;
    const arch_size = stockArchChar(info);
    const bk: u32 = if (D == 256 and dt != .float32 and arch_size == 'd')
        32
    else if (D < 128)
        32
    else
        16;
    return .{
        .bq = 32,
        .bk = bk,
        .wm = 4,
        .wn = if (D == 256) 2 else 1,
    };
}

/// Single owner of non-NAX Stock MLX 0.33.0 `attention_split` (`split_steel`) tile/block parameters.
/// Matches Stock MLX `scaled_dot_product_attention.cpp:1049-1086` (including `arch_gen < 15` for gen-0).
pub fn planSplitSteel(info: device.DeviceInfo, shape: StockSdpaShape) ?SplitSteelParams {
    if (!supportsSteelHeadDim(shape.D)) return null;
    if (shape.B == 0 or shape.H == 0 or shape.kvH == 0 or shape.qL == 0 or shape.kL == 0 or (shape.H % shape.kvH) != 0) {
        return null;
    }
    const gqa: u32 = shape.H / shape.kvH;
    const arch_gen = info.gpuArchGen();
    const arch_size = stockArchChar(info);
    var bq: u32 = 32;
    var bk: u32 = 32;
    var wm: u32 = 4;
    var wn: u32 = if (shape.D >= 128) 2 else 1;
    var target_tgs: u32 = 160;
    if (shape.D == 256) {
        const before_m3 = arch_gen < 15;
        const ultra = arch_size == 'd';
        if (shape.dtype == .float32) {
            bk = 16;
        } else if (@as(u64, gqa) * @as(u64, shape.qL) <= 48 and shape.kL >= 8192) {
            bq = 48;
            wm = 6;
            wn = if (before_m3 and shape.dtype == .bfloat16) 2 else 1;
            target_tgs = if (before_m3 and ultra) 320 else 160;
        } else if (shape.kL >= 1024 and !(before_m3 and ultra)) {
            bk = 16;
        }
    }
    if (arch_size == 'g' or arch_size == 'p') target_tgs /= 2;
    const row_groups: u32 = ceilDiv(gqa * shape.qL, bq);
    const nk: u32 = ceilDiv(shape.kL, bk);
    const current_tgs: u32 = @max(@as(u32, 1), shape.B * shape.kvH * row_groups);
    const blocks0: u32 = @max(@as(u32, 1), target_tgs / current_tgs);
    const split_blocks: u32 = ceilDiv(nk, blocks0);
    const blocks: u32 = ceilDiv(nk, split_blocks);
    return .{
        .blocks = blocks,
        .split_blocks = split_blocks,
        .row_groups = row_groups,
        .bq = bq,
        .bk = bk,
        .wm = wm,
        .wn = wn,
    };
}

pub const PlanOpts = struct {
    is_causal: bool = false,
    has_arr_mask: bool = false,
    has_sinks: bool = false,
    window_size: i32 = -1,
    output_logsumexp: bool = false,
    force_fused: bool = false,
    enable_tf32: bool = true,
    is_gpu_stream: bool = true,
};

pub const FullNaxPad96Params = struct {
    pad_to: u32 = 96,
    bq: u32 = 64,
    bk: u32 = 32,
    wm: u32 = 4,
    wn: u32 = 1,
};

pub const FULL_NAX_PAD96_PARAMS: FullNaxPad96Params = .{};

pub const StockSdpaPlan = union(enum) {
    refuse_force_fused: []const u8,
    /// Intended: Stock MLX's own `ScaledDotProductAttention::use_fallback` selected unfused attention.
    unfused,
    full_blocked_d512,
    split_nax: SplitNaxParams,
    split_steel: SplitSteelParams,
    vector_1pass: struct {
        csl: bool,
    },
    vector_2pass: struct {
        csl: bool,
        blocks: u32,
        use_gqa_p1: bool,
    },
    full_nax: FullNaxParams,
    full_nax_pad96: FullNaxPad96Params,
    full_steel: FullSteelParams,
    /// Fail-closed: Stock MLX chose a kernel that is not available; caller must fail naming it.
    unavailable: StockSdpaChoice,
};

/// Single-pass Stock MLX 0.33.0 SDPA chooser & launch planner (`#1302`, `#1345`, `#1484`).
/// Serves all three float dtypes (`float16`, `bfloat16`, `float32`) for both
/// `mlx_fast_scaled_dot_product_attention` and stand-in hooks.
/// Computes every predicate once with zero heap allocations, locks, or redundant helper calls,
/// and never silently falls back when a stock kernel is unavailable.
pub fn plan(
    info: device.DeviceInfo,
    shape: StockSdpaShape,
    opts: PlanOpts,
) StockSdpaPlan {
    const is_metal_gpu = opts.is_gpu_stream and info.backend == .metal;
    const has_mask = opts.is_causal or opts.has_arr_mask;

    if (!is_metal_gpu) {
        if (opts.force_fused) {
            return .{ .refuse_force_fused = "[scaled_dot_product_attention] Fused attention kernels require a GPU stream." };
        }
        return .unfused;
    }
    if (shape.kvH == 0 or (shape.H % shape.kvH) != 0) {
        if (opts.force_fused) {
            return .{ .refuse_force_fused = "[scaled_dot_product_attention] force_fused=True requires valid GQA head counts." };
        }
        return .unfused;
    }

    const gqa: u32 = shape.H / shape.kvH;
    const gqa_u64: u64 = gqa;
    const nax = info.supportsNax();
    const is_nax_split = useNaxSplitCore(nax, shape.D, shape.dtype, opts.enable_tf32);
    const is_split = useSplitCore(true, info.gpuArchGen(), shape, gqa_u64, is_nax_split, opts.has_arr_mask, opts.has_sinks, opts.window_size, opts.output_logsumexp);
    const refusal = forceFusedRefusalReasonCore(true, nax, shape, gqa_u64, is_split, has_mask, opts.has_arr_mask, opts.is_causal, opts.window_size, opts.output_logsumexp, opts.enable_tf32);

    if (opts.force_fused) {
        if (refusal) |reason| {
            return .{ .refuse_force_fused = reason };
        }
    }
    if (shape.B == 0 or shape.H == 0 or shape.qL == 0 or shape.kL == 0) {
        return .unfused;
    }

    const fused_ok = (refusal == null);
    const blocked_d512 = useBlockedD512Core(true, nax, shape, opts.has_arr_mask, opts.is_causal, opts.has_sinks, opts.window_size, opts.output_logsumexp);
    const bh: u64 = @as(u64, shape.B) * @as(u64, shape.H);
    const sq_sk: u64 = @as(u64, shape.qL) * @as(u64, shape.kL);
    const scores_elems_fits = blk: {
        const total = std.math.mul(u64, bh, sq_sk) catch break :blk false;
        break :blk total <= std.math.maxInt(u32);
    };
    const must_fuse_large_scores = !scores_elems_fits and fused_ok;

    if (!opts.force_fused and !must_fuse_large_scores and
        useFallbackCore(nax, shape, bh, gqa_u64, fused_ok, blocked_d512, opts.has_arr_mask, opts.is_causal, opts.output_logsumexp, opts.enable_tf32))
    {
        return .unfused;
    }

    const is_float_dt = (shape.dtype == .float16 or shape.dtype == .bfloat16 or shape.dtype == .float32);

    if (is_split) {
        if (is_nax_split) {
            if (!is_float_dt or !supportsSplitNaxDims(shape.D, shape.V_D)) {
                return .{ .unavailable = .split_nax };
            }
            return .{ .split_nax = planSplitNax(info, shape.B, shape.H, shape.kvH, shape.qL, shape.kL, shape.D) };
        }
        if (is_float_dt) {
            if (planSplitSteel(info, shape)) |sp| return .{ .split_steel = sp };
        }
        return .{ .unavailable = .split_metal };
    }

    if (shape.qL <= 8) {
        const csl = opts.is_causal and shape.qL > 1;
        const devc = stockArchChar(info);
        const n_keys = stockVisibleKeys(shape.kL, shape.qL, opts.window_size, csl);
        if (stockShouldUseSdpa2PassFromVisible(devc, shape.H, shape.kvH, n_keys)) {
            if (!is_float_dt or !supportsVectorDims(shape.D, shape.V_D)) {
                return .{ .unavailable = .vector_2pass };
            }
            const blocks = stockSdpa2PassBlocksFromVisible(devc, gqa, shape.qL, n_keys);
            const gqa_dims = (shape.D == shape.V_D) and
                ((gqa == 8 and (shape.D == 64 or shape.D == 128)) or
                    ((gqa == 12 or gqa == 16) and shape.D == 128));
            const use_gqa_p1 = !opts.has_arr_mask and !opts.has_sinks and opts.window_size <= 0 and
                shape.qL == 1 and shape.kL >= 8192 and gqa_dims;
            return .{ .vector_2pass = .{
                .csl = csl,
                .blocks = blocks,
                .use_gqa_p1 = use_gqa_p1,
            } };
        }
        if (!is_float_dt or !supportsVectorDims(shape.D, shape.V_D)) {
            return .{ .unavailable = .vector };
        }
        return .{ .vector_1pass = .{ .csl = csl } };
    }

    if (blocked_d512) {
        return if (shape.dtype == .float16 or shape.dtype == .bfloat16)
            .full_blocked_d512
        else
            .{ .unavailable = .full_blocked_d512 };
    }

    if (nax and
        (shape.D == 64 or shape.D == 96 or shape.D == 128 or shape.D == 256 or shape.D == 512) and
        (opts.enable_tf32 or shape.dtype != .float32))
    {
        if (!is_float_dt or (opts.is_causal and !opts.has_arr_mask and shape.qL > shape.kL) or !supportsNaxFullDims(shape.D, shape.V_D)) {
            return .{ .unavailable = .full_nax };
        }
        const dsplit = (shape.D == 256 or shape.D == 512);
        const bq: u32 = if (shape.D == 512) 32 else 64;
        const wm: u32 = if (shape.D == 512) 2 else 4;
        const wn: u32 = if (dsplit) shape.D / 128 else 1;
        return .{ .full_nax = .{
            .bq = bq,
            .bk = 32,
            .wm = wm,
            .wn = wn,
            .dsplit = dsplit,
        } };
    }

    const pad_default = shape.qL >= 512 and shape.kL >= 512 and !opts.is_causal and !opts.has_arr_mask and !opts.has_sinks;
    if ((shape.D == 72 or shape.D == 80) and !opts.output_logsumexp and nax and
        (shape.dtype == .float16 or shape.dtype == .bfloat16) and pad_default)
    {
        return if (shape.D == shape.V_D) .{ .full_nax_pad96 = FULL_NAX_PAD96_PARAMS } else .{ .unavailable = .full_nax_pad96 };
    }

    if (!is_float_dt or (opts.is_causal and !opts.has_arr_mask and shape.qL > shape.kL)) {
        return .{ .unavailable = .full_steel };
    }
    if (planFullSteel(info, shape.dtype, shape.D, shape.V_D)) |fs| {
        return .{ .full_steel = fs };
    }
    return .{ .unavailable = .full_steel };
}

// ══════════════════════════════════════════════════════════════════════════════
// Scratch Sizing, Metal Unit Mapping, op_contract Validation & Dispatch
// ══════════════════════════════════════════════════════════════════════════════

pub const ScratchSpec = struct {
    dims: [5]i32,
    ndim: usize,
    dtype: types.DType,
    pub fn shape(self: *const ScratchSpec) []const i32 {
        return self.dims[0..self.ndim];
    }
};

pub fn scratchFor2Pass(dt: types.DType, B: u32, HQ: u32, SQ: u32, blocks: u32, D: u32) Error![3]ScratchSpec {
    const b_i32 = std.math.cast(i32, B) orelse return Error.InvalidShape;
    const hq_i32 = std.math.cast(i32, HQ) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, SQ) orelse return Error.InvalidShape;
    const bl_i32 = std.math.cast(i32, blocks) orelse return Error.InvalidShape;
    const d_i32 = std.math.cast(i32, D) orelse return Error.InvalidShape;
    return .{
        .{ .dims = .{ b_i32, hq_i32, sq_i32, bl_i32, d_i32 }, .ndim = 5, .dtype = dt },
        .{ .dims = .{ b_i32, hq_i32, sq_i32, bl_i32, 0 }, .ndim = 4, .dtype = .float32 },
        .{ .dims = .{ b_i32, hq_i32, sq_i32, bl_i32, 0 }, .ndim = 4, .dtype = .float32 },
    };
}

pub fn scratchForSplit(B: u32, HQ: u32, SQ: u32, blocks: u32, D: u32) Error![3]ScratchSpec {
    return scratchFor2Pass(.float32, B, HQ, SQ, blocks, D);
}

/// Scratch buffers required for `.full_nax_pad96` (`D in {72, 80}` padded to `96` on NAX):
/// `[0] = q_pad [B, HQ, SQ, 96]`, `[1] = k_pad [B, HKV, SK, 96]`,
/// `[2] = v_pad [B, HKV, SK, 96]`, `[3] = o_pad [B, HQ, SQ, 96]`.
pub fn scratchForPad96(dt: types.DType, B: u32, HQ: u32, HKV: u32, SQ: u32, SK: u32) Error![4]ScratchSpec {
    if (dt != .bfloat16 and dt != .float16) return Error.InvalidDType;
    const pad_i32: i32 = @intCast(FULL_NAX_PAD96_PARAMS.pad_to);
    const b_i32 = std.math.cast(i32, B) orelse return Error.InvalidShape;
    const hq_i32 = std.math.cast(i32, HQ) orelse return Error.InvalidShape;
    const hkv_i32 = std.math.cast(i32, HKV) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, SQ) orelse return Error.InvalidShape;
    const sk_i32 = std.math.cast(i32, SK) orelse return Error.InvalidShape;
    return .{
        .{ .dims = .{ b_i32, hq_i32, sq_i32, pad_i32, 0 }, .ndim = 4, .dtype = dt },
        .{ .dims = .{ b_i32, hkv_i32, sk_i32, pad_i32, 0 }, .ndim = 4, .dtype = dt },
        .{ .dims = .{ b_i32, hkv_i32, sk_i32, pad_i32, 0 }, .ndim = 4, .dtype = dt },
        .{ .dims = .{ b_i32, hq_i32, sq_i32, pad_i32, 0 }, .ndim = 4, .dtype = dt },
    };
}

/// Single owner of the scratch buffers needed for `p` (`null` for single-pass / full / non-fused plans).
pub fn scratch(p: StockSdpaPlan, shape: StockSdpaShape) Error!?[3]ScratchSpec {
    return switch (p) {
        .vector_2pass => |v2| try scratchFor2Pass(shape.dtype, shape.B, shape.H, shape.qL, v2.blocks, shape.V_D),
        .split_nax => |sn| try scratchForSplit(shape.B, shape.H, shape.qL, sn.blocks, shape.D),
        .split_steel => |sp| try scratchForSplit(shape.B, shape.H, shape.qL, sp.blocks, shape.D),
        .vector_1pass, .full_nax, .full_steel, .unfused, .full_blocked_d512, .full_nax_pad96, .refuse_force_fused, .unavailable => null,
    };
}

/// Exact binary layout of Stock MLX `mlx::steel::AttnParams` (`steel/attn/params.h`).
const SteelAttnParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .stock_mlx;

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
const SteelAttnMaskParams = extern struct {
    pub const qs_kernel_abi: op_contract.ParamsTag = .stock_mlx;

    M_strides: [3]i64,
};

comptime {
    std.debug.assert(@sizeOf(SteelAttnParams) == 152);
    std.debug.assert(@offsetOf(SteelAttnParams, "Q_strides") == 56);
    std.debug.assert(@offsetOf(SteelAttnParams, "O_strides") == 128);
    std.debug.assert(@sizeOf(SteelAttnMaskParams) == 24);
}

pub const VectorMaskStrides = struct {
    kv_seq: i32 = 0,
    q_seq: i32 = 0,
    head: i32 = 0,
};

const ALL_FLOAT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .float16, .bfloat16, .float32 });
const MASK_ALL_FLOAT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bool_, .float16, .bfloat16, .float32 });

fn vectorUnitId(dt: types.DType) Error!metal_units.UnitId {
    return switch (dt) {
        .bfloat16, .float16, .float32 => .kg_ops_mlx_scaled_dot_product_attention,
        else => Error.UnsupportedDType,
    };
}

fn steelUnitId(dt: types.DType, is_nax: bool) Error!metal_units.UnitId {
    return switch (dt) {
        .bfloat16, .float16, .float32 => if (is_nax) .kg_ops_mlx_steel_attention_nax else .kg_ops_mlx_steel_attention,
        else => Error.UnsupportedDType,
    };
}

fn getUnitPso(
    dev: Device,
    cache: *PipelineCache,
    unit_id: metal_units.UnitId,
    fn_name_z: [:0]const u8,
    caller: MathCaller,
    fc: *const device.FnConstants,
) Error!Pipeline {
    const mm = types.resolvePrimaryMode(caller, metal_units.primaryMode(unit_id));
    return precompiled_catalog.compileUnitFc(cache, dev, .msl, metal_units.get(unit_id).source, fn_name_z, mm, fc);
}

fn vector1PassName(dt: types.DType, D: u32, V_D: u32) Error![:0]const u8 {
    if (D == 96 and V_D == 64) {
        return switch (dt) {
            .bfloat16 => "sdpa_vector_bfloat16_t_96_64",
            .float16 => "sdpa_vector_float16_t_96_64",
            .float32 => "sdpa_vector_float_96_64",
            else => Error.UnsupportedDType,
        };
    }
    if (D == 192 and V_D == 128) {
        return switch (dt) {
            .bfloat16 => "sdpa_vector_bfloat16_t_192_128",
            .float16 => "sdpa_vector_float16_t_192_128",
            .float32 => "sdpa_vector_float_192_128",
            else => Error.UnsupportedDType,
        };
    }
    if (D != V_D) return Error.UnsupportedOperation;
    return switch (dt) {
        .bfloat16 => switch (D) {
            64 => "sdpa_vector_bfloat16_t_64_64",
            96 => "sdpa_vector_bfloat16_t_96_96",
            128 => "sdpa_vector_bfloat16_t_128_128",
            192 => "sdpa_vector_bfloat16_t_192_192",
            256 => "sdpa_vector_bfloat16_t_256_256",
            512 => "sdpa_vector_bfloat16_t_512_512",
            else => Error.UnsupportedOperation,
        },
        .float16 => switch (D) {
            64 => "sdpa_vector_float16_t_64_64",
            96 => "sdpa_vector_float16_t_96_96",
            128 => "sdpa_vector_float16_t_128_128",
            192 => "sdpa_vector_float16_t_192_192",
            256 => "sdpa_vector_float16_t_256_256",
            512 => "sdpa_vector_float16_t_512_512",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => "sdpa_vector_float_64_64",
            96 => "sdpa_vector_float_96_96",
            128 => "sdpa_vector_float_128_128",
            192 => "sdpa_vector_float_192_192",
            256 => "sdpa_vector_float_256_256",
            512 => "sdpa_vector_float_512_512",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

pub fn vector2Pass1Name(dt: types.DType, D: u32, V_D: u32) Error![:0]const u8 {
    if (D == 96 and V_D == 64) {
        return switch (dt) {
            .bfloat16 => "sdpa_vector_2pass_1_bfloat16_t_96_64",
            .float16 => "sdpa_vector_2pass_1_float16_t_96_64",
            .float32 => "sdpa_vector_2pass_1_float_96_64",
            else => Error.UnsupportedDType,
        };
    }
    if (D == 192 and V_D == 128) {
        return switch (dt) {
            .bfloat16 => "sdpa_vector_2pass_1_bfloat16_t_192_128",
            .float16 => "sdpa_vector_2pass_1_float16_t_192_128",
            .float32 => "sdpa_vector_2pass_1_float_192_128",
            else => Error.UnsupportedDType,
        };
    }
    if (D != V_D) return Error.UnsupportedOperation;
    return switch (dt) {
        .bfloat16 => switch (D) {
            64 => "sdpa_vector_2pass_1_bfloat16_t_64_64",
            96 => "sdpa_vector_2pass_1_bfloat16_t_96_96",
            128 => "sdpa_vector_2pass_1_bfloat16_t_128_128",
            192 => "sdpa_vector_2pass_1_bfloat16_t_192_192",
            256 => "sdpa_vector_2pass_1_bfloat16_t_256_256",
            512 => "sdpa_vector_2pass_1_bfloat16_t_512_512",
            else => Error.UnsupportedOperation,
        },
        .float16 => switch (D) {
            64 => "sdpa_vector_2pass_1_float16_t_64_64",
            96 => "sdpa_vector_2pass_1_float16_t_96_96",
            128 => "sdpa_vector_2pass_1_float16_t_128_128",
            192 => "sdpa_vector_2pass_1_float16_t_192_192",
            256 => "sdpa_vector_2pass_1_float16_t_256_256",
            512 => "sdpa_vector_2pass_1_float16_t_512_512",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => "sdpa_vector_2pass_1_float_64_64",
            96 => "sdpa_vector_2pass_1_float_96_96",
            128 => "sdpa_vector_2pass_1_float_128_128",
            192 => "sdpa_vector_2pass_1_float_192_192",
            256 => "sdpa_vector_2pass_1_float_256_256",
            512 => "sdpa_vector_2pass_1_float_512_512",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

fn vector2Pass1Tk1Name(dt: types.DType, D: u32, V_D: u32) ?[:0]const u8 {
    if (D != V_D) return null;
    return switch (dt) {
        .bfloat16 => if (D == 256) "sdpa_vector_2pass_1_bfloat16_t_256_256_tk1" else null,
        .float16 => if (D == 256) "sdpa_vector_2pass_1_float16_t_256_256_tk1" else null,
        .float32 => switch (D) {
            192 => "sdpa_vector_2pass_1_float_192_192_tk1",
            256 => "sdpa_vector_2pass_1_float_256_256_tk1",
            else => null,
        },
        else => null,
    };
}

fn vector2Pass1GqaName(dt: types.DType, gqa: u32, D: u32, V_D: u32) ?[:0]const u8 {
    if (D != V_D) return null;
    return switch (dt) {
        .bfloat16 => switch (gqa) {
            8 => switch (D) {
                64 => "sdpa_vector_2pass_1_gqa_8_bfloat16_t_64_64",
                128 => "sdpa_vector_2pass_1_gqa_8_bfloat16_t_128_128",
                else => null,
            },
            12 => if (D == 128) "sdpa_vector_2pass_1_gqa_12_bfloat16_t_128_128" else null,
            16 => if (D == 128) "sdpa_vector_2pass_1_gqa_16_bfloat16_t_128_128" else null,
            else => null,
        },
        .float16 => switch (gqa) {
            8 => switch (D) {
                64 => "sdpa_vector_2pass_1_gqa_8_float16_t_64_64",
                128 => "sdpa_vector_2pass_1_gqa_8_float16_t_128_128",
                else => null,
            },
            12 => if (D == 128) "sdpa_vector_2pass_1_gqa_12_float16_t_128_128" else null,
            16 => if (D == 128) "sdpa_vector_2pass_1_gqa_16_float16_t_128_128" else null,
            else => null,
        },
        .float32 => switch (gqa) {
            8 => switch (D) {
                64 => "sdpa_vector_2pass_1_gqa_8_float_64_64",
                128 => "sdpa_vector_2pass_1_gqa_8_float_128_128",
                else => null,
            },
            12 => if (D == 128) "sdpa_vector_2pass_1_gqa_12_float_128_128" else null,
            16 => if (D == 128) "sdpa_vector_2pass_1_gqa_16_float_128_128" else null,
            else => null,
        },
        else => null,
    };
}

fn vector2Pass2Name(dt: types.DType, V_D: u32) Error![:0]const u8 {
    return switch (dt) {
        .bfloat16 => switch (V_D) {
            64 => "sdpa_vector_2pass_2_bfloat16_t_64",
            96 => "sdpa_vector_2pass_2_bfloat16_t_96",
            128 => "sdpa_vector_2pass_2_bfloat16_t_128",
            192 => "sdpa_vector_2pass_2_bfloat16_t_192",
            256 => "sdpa_vector_2pass_2_bfloat16_t_256",
            512 => "sdpa_vector_2pass_2_bfloat16_t_512",
            else => Error.UnsupportedOperation,
        },
        .float16 => switch (V_D) {
            64 => "sdpa_vector_2pass_2_float16_t_64",
            96 => "sdpa_vector_2pass_2_float16_t_96",
            128 => "sdpa_vector_2pass_2_float16_t_128",
            192 => "sdpa_vector_2pass_2_float16_t_192",
            256 => "sdpa_vector_2pass_2_float16_t_256",
            512 => "sdpa_vector_2pass_2_float16_t_512",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (V_D) {
            64 => "sdpa_vector_2pass_2_float_64",
            96 => "sdpa_vector_2pass_2_float_96",
            128 => "sdpa_vector_2pass_2_float_128",
            192 => "sdpa_vector_2pass_2_float_192",
            256 => "sdpa_vector_2pass_2_float_256",
            512 => "sdpa_vector_2pass_2_float_512",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

fn splitReduceName(dt: types.DType, D: u32) Error![:0]const u8 {
    return switch (dt) {
        .bfloat16 => switch (D) {
            64 => "sdpa_split_reduce_bfloat16_t_64",
            72 => "sdpa_split_reduce_bfloat16_t_72",
            80 => "sdpa_split_reduce_bfloat16_t_80",
            96 => "sdpa_split_reduce_bfloat16_t_96",
            128 => "sdpa_split_reduce_bfloat16_t_128",
            192 => "sdpa_split_reduce_bfloat16_t_192",
            256 => "sdpa_split_reduce_bfloat16_t_256",
            else => Error.UnsupportedOperation,
        },
        .float16 => switch (D) {
            64 => "sdpa_split_reduce_float16_t_64",
            72 => "sdpa_split_reduce_float16_t_72",
            80 => "sdpa_split_reduce_float16_t_80",
            96 => "sdpa_split_reduce_float16_t_96",
            128 => "sdpa_split_reduce_float16_t_128",
            192 => "sdpa_split_reduce_float16_t_192",
            256 => "sdpa_split_reduce_float16_t_256",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => "sdpa_split_reduce_float_64",
            72 => "sdpa_split_reduce_float_72",
            80 => "sdpa_split_reduce_float_80",
            96 => "sdpa_split_reduce_float_96",
            128 => "sdpa_split_reduce_float_128",
            192 => "sdpa_split_reduce_float_192",
            256 => "sdpa_split_reduce_float_256",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

fn splitNaxName(dt: types.DType, D: u32) Error![:0]const u8 {
    return switch (dt) {
        .bfloat16 => switch (D) {
            64 => "steel_attention_split_bfloat16_bk32_bd64_wn1",
            96 => "steel_attention_split_bfloat16_bk32_bd96_wn1",
            128 => "steel_attention_split_bfloat16_bk32_bd128_wn1",
            192 => "steel_attention_split_bfloat16_bk32_bd192_wn1",
            256 => "steel_attention_split_bfloat16_bk32_bd256_wn2",
            else => Error.UnsupportedOperation,
        },
        .float16 => switch (D) {
            64 => "steel_attention_split_float16_bk32_bd64_wn1",
            96 => "steel_attention_split_float16_bk32_bd96_wn1",
            128 => "steel_attention_split_float16_bk32_bd128_wn1",
            192 => "steel_attention_split_float16_bk32_bd192_wn1",
            256 => "steel_attention_split_float16_bk32_bd256_wn2",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => "steel_attention_split_float32_bk32_bd64_wn1",
            96 => "steel_attention_split_float32_bk32_bd96_wn1",
            128 => "steel_attention_split_float32_bk32_bd128_wn1",
            192 => "steel_attention_split_float32_bk32_bd192_wn1",
            256 => "steel_attention_split_float32_bk32_bd256_wn2",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

fn splitSteelName(dt: types.DType, bq: u32, bk: u32, D: u32, wm: u32, wn: u32) Error![:0]const u8 {
    return switch (dt) {
        .bfloat16 => switch (D) {
            64 => "steel_attention_split_bfloat16_bq32_bk32_bd64_wm4_wn1",
            72 => "steel_attention_split_bfloat16_bq32_bk32_bd72_wm4_wn1",
            80 => "steel_attention_split_bfloat16_bq32_bk32_bd80_wm4_wn1",
            96 => "steel_attention_split_bfloat16_bq32_bk32_bd96_wm4_wn1",
            128 => "steel_attention_split_bfloat16_bq32_bk32_bd128_wm4_wn2",
            192 => "steel_attention_split_bfloat16_bq32_bk32_bd192_wm4_wn2",
            256 => if (bq == 48 and wm == 6 and wn == 2)
                "steel_attention_split_bfloat16_bq48_bk32_bd256_wm6_wn2"
            else if (bq == 48 and wm == 6 and wn == 1)
                "steel_attention_split_bfloat16_bq48_bk32_bd256_wm6_wn1"
            else if (bk == 32)
                "steel_attention_split_bfloat16_bq32_bk32_bd256_wm4_wn2"
            else
                "steel_attention_split_bfloat16_bq32_bk16_bd256_wm4_wn2",
            else => Error.UnsupportedOperation,
        },
        .float16 => switch (D) {
            64 => "steel_attention_split_float16_bq32_bk32_bd64_wm4_wn1",
            72 => "steel_attention_split_float16_bq32_bk32_bd72_wm4_wn1",
            80 => "steel_attention_split_float16_bq32_bk32_bd80_wm4_wn1",
            96 => "steel_attention_split_float16_bq32_bk32_bd96_wm4_wn1",
            128 => "steel_attention_split_float16_bq32_bk32_bd128_wm4_wn2",
            192 => "steel_attention_split_float16_bq32_bk32_bd192_wm4_wn2",
            256 => if (bq == 48 and wm == 6 and wn == 1)
                "steel_attention_split_float16_bq48_bk32_bd256_wm6_wn1"
            else if (bk == 32)
                "steel_attention_split_float16_bq32_bk32_bd256_wm4_wn2"
            else
                "steel_attention_split_float16_bq32_bk16_bd256_wm4_wn2",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => "steel_attention_split_float32_bq32_bk32_bd64_wm4_wn1",
            72 => "steel_attention_split_float32_bq32_bk32_bd72_wm4_wn1",
            80 => "steel_attention_split_float32_bq32_bk32_bd80_wm4_wn1",
            96 => "steel_attention_split_float32_bq32_bk32_bd96_wm4_wn1",
            128 => "steel_attention_split_float32_bq32_bk32_bd128_wm4_wn2",
            192 => "steel_attention_split_float32_bq32_bk32_bd192_wm4_wn2",
            256 => "steel_attention_split_float32_bq32_bk16_bd256_wm4_wn2",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

pub fn fullNaxName(dt: types.DType, D: u32, V_D: u32, bool_mask: bool) Error![:0]const u8 {
    if (D == 96 and V_D == 64) {
        return switch (dt) {
            .bfloat16 => if (bool_mask) "steel_attention_bfloat16_bq64_bk32_bd96_bv64_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq64_bk32_bd96_bv64_wm4_wn1_maskbfloat16",
            .float16 => if (bool_mask) "steel_attention_float16_bq64_bk32_bd96_bv64_wm4_wn1_maskbool_" else "steel_attention_float16_bq64_bk32_bd96_bv64_wm4_wn1_maskfloat16",
            .float32 => if (bool_mask) "steel_attention_float32_bq64_bk32_bd96_bv64_wm4_wn1_maskbool_" else "steel_attention_float32_bq64_bk32_bd96_bv64_wm4_wn1_maskfloat32",
            else => Error.UnsupportedDType,
        };
    }
    if (D != V_D) return Error.UnsupportedOperation;
    return switch (dt) {
        .bfloat16 => switch (D) {
            64 => if (bool_mask) "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbfloat16",
            96 => if (bool_mask) "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbfloat16",
            128 => if (bool_mask) "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbfloat16",
            256 => if (bool_mask) "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16",
            512 => if (bool_mask) "steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_" else "steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbfloat16",
            else => Error.UnsupportedOperation,
        },
        .float16 => switch (D) {
            64 => if (bool_mask) "steel_attention_float16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_" else "steel_attention_float16_bq64_bk32_bd64_bv64_wm4_wn1_maskfloat16",
            96 => if (bool_mask) "steel_attention_float16_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_" else "steel_attention_float16_bq64_bk32_bd96_bv96_wm4_wn1_maskfloat16",
            128 => if (bool_mask) "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_" else "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat16",
            256 => if (bool_mask) "steel_attention_dsplit_float16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_dsplit_float16_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat16",
            512 => if (bool_mask) "steel_attention_dsplit_float16_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_" else "steel_attention_dsplit_float16_bq32_bk32_bd512_bv512_wm2_wn4_maskfloat16",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => if (bool_mask) "steel_attention_float32_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_" else "steel_attention_float32_bq64_bk32_bd64_bv64_wm4_wn1_maskfloat32",
            96 => if (bool_mask) "steel_attention_float32_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_" else "steel_attention_float32_bq64_bk32_bd96_bv96_wm4_wn1_maskfloat32",
            128 => if (bool_mask) "steel_attention_float32_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_" else "steel_attention_float32_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat32",
            256 => if (bool_mask) "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat32",
            512 => if (bool_mask) "steel_attention_dsplit_float32_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_" else "steel_attention_dsplit_float32_bq32_bk32_bd512_bv512_wm2_wn4_maskfloat32",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

pub fn fullSteelName(dt: types.DType, bk: u32, D: u32, V_D: u32, bool_mask: bool) Error![:0]const u8 {
    if (D == 96 and V_D == 64) {
        return switch (dt) {
            .bfloat16 => if (bool_mask) "steel_attention_bfloat16_bq32_bk32_bd96_bv64_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq32_bk32_bd96_bv64_wm4_wn1_maskbfloat16",
            .float16 => if (bool_mask) "steel_attention_float16_bq32_bk32_bd96_bv64_wm4_wn1_maskbool_" else "steel_attention_float16_bq32_bk32_bd96_bv64_wm4_wn1_maskfloat16",
            .float32 => if (bool_mask) "steel_attention_float32_bq32_bk32_bd96_bv64_wm4_wn1_maskbool_" else "steel_attention_float32_bq32_bk32_bd96_bv64_wm4_wn1_maskfloat32",
            else => Error.UnsupportedDType,
        };
    }
    if (D != V_D) return Error.UnsupportedOperation;
    return switch (dt) {
        .bfloat16 => switch (D) {
            64 => if (bool_mask) "steel_attention_bfloat16_bq32_bk32_bd64_bv64_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq32_bk32_bd64_bv64_wm4_wn1_maskbfloat16",
            72 => if (bool_mask) "steel_attention_bfloat16_bq32_bk32_bd72_bv72_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq32_bk32_bd72_bv72_wm4_wn1_maskbfloat16",
            80 => if (bool_mask) "steel_attention_bfloat16_bq32_bk32_bd80_bv80_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq32_bk32_bd80_bv80_wm4_wn1_maskbfloat16",
            96 => if (bool_mask) "steel_attention_bfloat16_bq32_bk32_bd96_bv96_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq32_bk32_bd96_bv96_wm4_wn1_maskbfloat16",
            128 => if (bool_mask) "steel_attention_bfloat16_bq32_bk16_bd128_bv128_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq32_bk16_bd128_bv128_wm4_wn1_maskbfloat16",
            192 => if (bool_mask) "steel_attention_bfloat16_bq32_bk16_bd192_bv192_wm4_wn1_maskbool_" else "steel_attention_bfloat16_bq32_bk16_bd192_bv192_wm4_wn1_maskbfloat16",
            256 => if (bk == 32)
                (if (bool_mask) "steel_attention_bfloat16_bq32_bk32_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_bfloat16_bq32_bk32_bd256_bv256_wm4_wn2_maskbfloat16")
            else
                (if (bool_mask) "steel_attention_bfloat16_bq32_bk16_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_bfloat16_bq32_bk16_bd256_bv256_wm4_wn2_maskbfloat16"),
            else => Error.UnsupportedOperation,
        },
        .float16 => switch (D) {
            64 => if (bool_mask) "steel_attention_float16_bq32_bk32_bd64_bv64_wm4_wn1_maskbool_" else "steel_attention_float16_bq32_bk32_bd64_bv64_wm4_wn1_maskfloat16",
            72 => if (bool_mask) "steel_attention_float16_bq32_bk32_bd72_bv72_wm4_wn1_maskbool_" else "steel_attention_float16_bq32_bk32_bd72_bv72_wm4_wn1_maskfloat16",
            80 => if (bool_mask) "steel_attention_float16_bq32_bk32_bd80_bv80_wm4_wn1_maskbool_" else "steel_attention_float16_bq32_bk32_bd80_bv80_wm4_wn1_maskfloat16",
            96 => if (bool_mask) "steel_attention_float16_bq32_bk32_bd96_bv96_wm4_wn1_maskbool_" else "steel_attention_float16_bq32_bk32_bd96_bv96_wm4_wn1_maskfloat16",
            128 => if (bool_mask) "steel_attention_float16_bq32_bk16_bd128_bv128_wm4_wn1_maskbool_" else "steel_attention_float16_bq32_bk16_bd128_bv128_wm4_wn1_maskfloat16",
            192 => if (bool_mask) "steel_attention_float16_bq32_bk16_bd192_bv192_wm4_wn1_maskbool_" else "steel_attention_float16_bq32_bk16_bd192_bv192_wm4_wn1_maskfloat16",
            256 => if (bk == 32)
                (if (bool_mask) "steel_attention_float16_bq32_bk32_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_float16_bq32_bk32_bd256_bv256_wm4_wn2_maskfloat16")
            else
                (if (bool_mask) "steel_attention_float16_bq32_bk16_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_float16_bq32_bk16_bd256_bv256_wm4_wn2_maskfloat16"),
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => if (bool_mask) "steel_attention_float32_bq32_bk32_bd64_bv64_wm4_wn1_maskbool_" else "steel_attention_float32_bq32_bk32_bd64_bv64_wm4_wn1_maskfloat32",
            72 => if (bool_mask) "steel_attention_float32_bq32_bk32_bd72_bv72_wm4_wn1_maskbool_" else "steel_attention_float32_bq32_bk32_bd72_bv72_wm4_wn1_maskfloat32",
            80 => if (bool_mask) "steel_attention_float32_bq32_bk32_bd80_bv80_wm4_wn1_maskbool_" else "steel_attention_float32_bq32_bk32_bd80_bv80_wm4_wn1_maskfloat32",
            96 => if (bool_mask) "steel_attention_float32_bq32_bk32_bd96_bv96_wm4_wn1_maskbool_" else "steel_attention_float32_bq32_bk32_bd96_bv96_wm4_wn1_maskfloat32",
            128 => if (bool_mask) "steel_attention_float32_bq32_bk16_bd128_bv128_wm4_wn1_maskbool_" else "steel_attention_float32_bq32_bk16_bd128_bv128_wm4_wn1_maskfloat32",
            192 => if (bool_mask) "steel_attention_float32_bq32_bk16_bd192_bv192_wm4_wn1_maskbool_" else "steel_attention_float32_bq32_bk16_bd192_bv192_wm4_wn1_maskfloat32",
            256 => if (bool_mask) "steel_attention_float32_bq32_bk16_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_float32_bq32_bk16_bd256_bv256_wm4_wn2_maskfloat32",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

pub const FullKernelSpec = struct {
    name: [:0]const u8,
    bq: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

fn fullNaxSpec(dt: types.DType, D: u32, V_D: u32, bool_mask: bool) Error!FullKernelSpec {
    const name = try fullNaxName(dt, D, V_D, bool_mask);
    if (D == 96 and V_D == 64) return .{ .name = name, .bq = 64, .bk = 32, .wm = 4, .wn = 1 };
    return switch (D) {
        64, 96, 128 => .{ .name = name, .bq = 64, .bk = 32, .wm = 4, .wn = 1 },
        256 => .{ .name = name, .bq = 64, .bk = 32, .wm = 4, .wn = 2 },
        512 => .{ .name = name, .bq = 32, .bk = 32, .wm = 2, .wn = 4 },
        else => Error.UnsupportedOperation,
    };
}

fn fullSteelSpec(dt: types.DType, bk: u32, D: u32, V_D: u32, bool_mask: bool) Error!FullKernelSpec {
    const name = try fullSteelName(dt, bk, D, V_D, bool_mask);
    if (D == 96 and V_D == 64) return .{ .name = name, .bq = 32, .bk = 32, .wm = 4, .wn = 1 };
    return switch (D) {
        64, 72, 80, 96 => .{ .name = name, .bq = 32, .bk = 32, .wm = 4, .wn = 1 },
        128, 192 => .{ .name = name, .bq = 32, .bk = 16, .wm = 4, .wn = 1 },
        256 => switch (dt) {
            .bfloat16, .float16 => if (bk == 32)
                .{ .name = name, .bq = 32, .bk = 32, .wm = 4, .wn = 2 }
            else
                .{ .name = name, .bq = 32, .bk = 16, .wm = 4, .wn = 2 },
            .float32 => .{ .name = name, .bq = 32, .bk = 16, .wm = 4, .wn = 2 },
            else => Error.UnsupportedDType,
        },
        else => Error.UnsupportedOperation,
    };
}

/// Single-owner full-attention kernel resolver (#2489): selects the compiled `fullNaxName` /
/// `fullSteelName` kernel and refuses (`Error.InvalidShape`) any caller `bq`/`bk`/`wm`/`wn`
/// that disagrees with the compiled tile geometry.
pub fn resolveFullKernel(
    is_nax: bool,
    dt: types.DType,
    D: u32,
    V_D: u32,
    bool_mask: bool,
    bq: u32,
    bk: u32,
    wm: u32,
    wn: u32,
) Error![:0]const u8 {
    const spec = if (is_nax)
        try fullNaxSpec(dt, D, V_D, bool_mask)
    else
        try fullSteelSpec(dt, bk, D, V_D, bool_mask);
    if (bq != spec.bq or bk != spec.bk or wm != spec.wm or wn != spec.wn) {
        return Error.InvalidShape;
    }
    return spec.name;
}

// ── op_contract definitions ───────────────────────────────────────────────────

pub const StockVec1PArg = enum(u8) { q, k, v, mask, sinks, o };
pub const StockVec1PRoute = enum(u8) { metal = 0 };

fn validateBaseSdpa4D(
    q: op_contract.ArgFacts,
    k: op_contract.ArgFacts,
    v: op_contract.ArgFacts,
    o: op_contract.ArgFacts,
    sinks_opt: ?op_contract.ArgFacts,
) op_contract.Error!op_contract.SdpaDims {
    const d = try op_contract.sdpaDims(q, k, v, o);
    if (sinks_opt) |sf| {
        if (sf.shape[0] != @as(i32, @intCast(d.HQ))) return error.InvalidShape;
    }
    return d;
}

fn validateBaseSdpa4DAsym(
    q: op_contract.ArgFacts,
    k: op_contract.ArgFacts,
    v: op_contract.ArgFacts,
    o: op_contract.ArgFacts,
    sinks_opt: ?op_contract.ArgFacts,
) op_contract.Error!op_contract.SdpaDimsAsym {
    const d = try op_contract.sdpaDimsAsym(q, k, v, o);
    if (sinks_opt) |sf| {
        if (sf.shape[0] != @as(i32, @intCast(d.HQ))) return error.InvalidShape;
    }
    return d;
}

fn vec1PDims(
    facts: *const op_contract.Facts(StockVec1PArg),
    _: void,
) op_contract.Error!op_contract.Need(StockVec1PArg, op_contract.SdpaDimsAsym) {
    const d = try validateBaseSdpa4DAsym(
        facts.get(.q) orelse return error.InvalidShape,
        facts.get(.k) orelse return error.InvalidShape,
        facts.get(.v) orelse return error.InvalidShape,
        facts.get(.o) orelse return error.InvalidShape,
        facts.get(.sinks),
    );
    return .{
        .dims = d,
        .elems = .init(.{
            .q = d.q_elems,
            .k = d.k_elems,
            .v = d.v_elems,
            .mask = if (facts.get(.mask) != null) 1 else 0,
            .sinks = if (facts.get(.sinks) != null) d.HQ else 0,
            .o = d.o_elems,
        }),
    };
}

pub const sdpa_stock_vec1p_contract: op_contract.OpContract(
    StockVec1PArg,
    StockVec1PRoute,
    void,
    op_contract.SdpaDimsAsym,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec1PArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec1PArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .mask = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.any, .dtypes = MASK_ALL_FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec1PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .o = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec1PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            "sdpa_vector_bfloat16_t_64_64",
            "sdpa_vector_bfloat16_t_96_64",
            "sdpa_vector_bfloat16_t_96_96",
            "sdpa_vector_bfloat16_t_128_128",
            "sdpa_vector_bfloat16_t_192_128",
            "sdpa_vector_bfloat16_t_192_192",
            "sdpa_vector_bfloat16_t_256_256",
            "sdpa_vector_bfloat16_t_512_512",
            "sdpa_vector_float16_t_64_64",
            "sdpa_vector_float16_t_96_64",
            "sdpa_vector_float16_t_96_96",
            "sdpa_vector_float16_t_128_128",
            "sdpa_vector_float16_t_192_128",
            "sdpa_vector_float16_t_192_192",
            "sdpa_vector_float16_t_256_256",
            "sdpa_vector_float16_t_512_512",
            "sdpa_vector_float_64_64",
            "sdpa_vector_float_96_64",
            "sdpa_vector_float_96_96",
            "sdpa_vector_float_128_128",
            "sdpa_vector_float_192_128",
            "sdpa_vector_float_192_192",
            "sdpa_vector_float_256_256",
            "sdpa_vector_float_512_512",
        },
    }),
    .dims = vec1PDims,
};

pub const StockVec2PArg = enum(u8) { q, k, v, mask, sinks, partial_o, sums, maxs, o };
pub const StockVec2PRoute = enum(u8) { metal = 0 };

fn vec2PDims(
    facts: *const op_contract.Facts(StockVec2PArg),
    blocks: u32,
) op_contract.Error!op_contract.Need(StockVec2PArg, op_contract.SdpaDimsAsym) {
    const d = try validateBaseSdpa4DAsym(
        facts.get(.q) orelse return error.InvalidShape,
        facts.get(.k) orelse return error.InvalidShape,
        facts.get(.v) orelse return error.InvalidShape,
        facts.get(.o) orelse return error.InvalidShape,
        facts.get(.sinks),
    );
    if (blocks == 0 or (blocks % 32) != 0) return error.InvalidShape;
    const bh = try op_contract.checkedMulU64(d.B, d.HQ);
    const bhsq = try op_contract.checkedMulU64(bh, d.SQ);
    const need_sm = try op_contract.checkedMulU64(bhsq, blocks);
    const need_po = try op_contract.checkedMulU64(need_sm, d.V_D);
    return .{
        .dims = d,
        .elems = .init(.{
            .q = d.q_elems,
            .k = d.k_elems,
            .v = d.v_elems,
            .mask = if (facts.get(.mask) != null) 1 else 0,
            .sinks = if (facts.get(.sinks) != null) d.HQ else 0,
            .partial_o = need_po,
            .sums = need_sm,
            .maxs = need_sm,
            .o = d.o_elems,
        }),
    };
}

pub const sdpa_stock_vec2p_contract: op_contract.OpContract(
    StockVec2PArg,
    StockVec2PRoute,
    u32,
    op_contract.SdpaDimsAsym,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec2PArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec2PArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .mask = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.any, .dtypes = MASK_ALL_FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec2PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .partial_o = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec2PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .sums = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .maxs = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .o = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockVec2PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            "sdpa_vector_2pass_1_bfloat16_t_64_64",
            "sdpa_vector_2pass_1_bfloat16_t_96_64",
            "sdpa_vector_2pass_1_bfloat16_t_96_96",
            "sdpa_vector_2pass_1_bfloat16_t_128_128",
            "sdpa_vector_2pass_1_bfloat16_t_192_128",
            "sdpa_vector_2pass_1_bfloat16_t_192_192",
            "sdpa_vector_2pass_1_bfloat16_t_256_256",
            "sdpa_vector_2pass_1_bfloat16_t_256_256_tk1",
            "sdpa_vector_2pass_1_bfloat16_t_512_512",
            "sdpa_vector_2pass_1_gqa_8_bfloat16_t_64_64",
            "sdpa_vector_2pass_1_gqa_8_bfloat16_t_128_128",
            "sdpa_vector_2pass_1_gqa_12_bfloat16_t_128_128",
            "sdpa_vector_2pass_1_gqa_16_bfloat16_t_128_128",
            "sdpa_vector_2pass_2_bfloat16_t_64",
            "sdpa_vector_2pass_2_bfloat16_t_96",
            "sdpa_vector_2pass_2_bfloat16_t_128",
            "sdpa_vector_2pass_2_bfloat16_t_192",
            "sdpa_vector_2pass_2_bfloat16_t_256",
            "sdpa_vector_2pass_2_bfloat16_t_512",
            "sdpa_vector_2pass_1_float16_t_64_64",
            "sdpa_vector_2pass_1_float16_t_96_64",
            "sdpa_vector_2pass_1_float16_t_96_96",
            "sdpa_vector_2pass_1_float16_t_128_128",
            "sdpa_vector_2pass_1_float16_t_192_128",
            "sdpa_vector_2pass_1_float16_t_192_192",
            "sdpa_vector_2pass_1_float16_t_256_256",
            "sdpa_vector_2pass_1_float16_t_256_256_tk1",
            "sdpa_vector_2pass_1_float16_t_512_512",
            "sdpa_vector_2pass_1_gqa_8_float16_t_64_64",
            "sdpa_vector_2pass_1_gqa_8_float16_t_128_128",
            "sdpa_vector_2pass_1_gqa_12_float16_t_128_128",
            "sdpa_vector_2pass_1_gqa_16_float16_t_128_128",
            "sdpa_vector_2pass_2_float16_t_64",
            "sdpa_vector_2pass_2_float16_t_96",
            "sdpa_vector_2pass_2_float16_t_128",
            "sdpa_vector_2pass_2_float16_t_192",
            "sdpa_vector_2pass_2_float16_t_256",
            "sdpa_vector_2pass_2_float16_t_512",
            "sdpa_vector_2pass_1_float_64_64",
            "sdpa_vector_2pass_1_float_96_64",
            "sdpa_vector_2pass_1_float_96_96",
            "sdpa_vector_2pass_1_float_128_128",
            "sdpa_vector_2pass_1_float_192_128",
            "sdpa_vector_2pass_1_float_192_192",
            "sdpa_vector_2pass_1_float_256_256",
            "sdpa_vector_2pass_1_float_192_192_tk1",
            "sdpa_vector_2pass_1_float_256_256_tk1",
            "sdpa_vector_2pass_1_float_512_512",
            "sdpa_vector_2pass_1_gqa_8_float_64_64",
            "sdpa_vector_2pass_1_gqa_8_float_128_128",
            "sdpa_vector_2pass_1_gqa_12_float_128_128",
            "sdpa_vector_2pass_1_gqa_16_float_128_128",
            "sdpa_vector_2pass_2_float_64",
            "sdpa_vector_2pass_2_float_96",
            "sdpa_vector_2pass_2_float_128",
            "sdpa_vector_2pass_2_float_192",
            "sdpa_vector_2pass_2_float_256",
            "sdpa_vector_2pass_2_float_512",
        },
    }),
    .dims = vec2PDims,
};

pub const StockSplitArg = enum(u8) { q, k, v, partials, sums, maxs, o };
pub const StockSplitRoute = enum(u8) { metal_nax = 0, metal_steel = 1 };

fn splitDims(
    facts: *const op_contract.Facts(StockSplitArg),
    blocks: u32,
) op_contract.Error!op_contract.Need(StockSplitArg, op_contract.SdpaDims) {
    const d = try validateBaseSdpa4D(
        facts.get(.q) orelse return error.InvalidShape,
        facts.get(.k) orelse return error.InvalidShape,
        facts.get(.v) orelse return error.InvalidShape,
        facts.get(.o) orelse return error.InvalidShape,
        null,
    );
    if (blocks == 0) return error.InvalidShape;
    const bh = try op_contract.checkedMulU64(d.B, d.HQ);
    const bhsq = try op_contract.checkedMulU64(bh, d.SQ);
    const need_sm = try op_contract.checkedMulU64(bhsq, blocks);
    const need_po = try op_contract.checkedMulU64(need_sm, d.D);
    return .{
        .dims = d,
        .elems = .init(.{
            .q = d.q_elems,
            .k = d.k_elems,
            .v = d.k_elems,
            .partials = need_po,
            .sums = need_sm,
            .maxs = need_sm,
            .o = d.q_elems,
        }),
    };
}

pub const BF16_SPLIT_REDUCE_KERNELS = [_][:0]const u8{
    "sdpa_split_reduce_bfloat16_t_64",
    "sdpa_split_reduce_bfloat16_t_72",
    "sdpa_split_reduce_bfloat16_t_80",
    "sdpa_split_reduce_bfloat16_t_96",
    "sdpa_split_reduce_bfloat16_t_128",
    "sdpa_split_reduce_bfloat16_t_192",
    "sdpa_split_reduce_bfloat16_t_256",
};

pub const BF16_SPLIT_STEEL_KERNELS = [_][:0]const u8{
    "steel_attention_split_bfloat16_bq32_bk32_bd64_wm4_wn1",
    "steel_attention_split_bfloat16_bq32_bk32_bd72_wm4_wn1",
    "steel_attention_split_bfloat16_bq32_bk32_bd80_wm4_wn1",
    "steel_attention_split_bfloat16_bq32_bk32_bd96_wm4_wn1",
    "steel_attention_split_bfloat16_bq32_bk32_bd128_wm4_wn2",
    "steel_attention_split_bfloat16_bq32_bk32_bd192_wm4_wn2",
    "steel_attention_split_bfloat16_bq32_bk16_bd256_wm4_wn2",
    "steel_attention_split_bfloat16_bq32_bk32_bd256_wm4_wn2",
    "steel_attention_split_bfloat16_bq48_bk32_bd256_wm6_wn1",
    "steel_attention_split_bfloat16_bq48_bk32_bd256_wm6_wn2",
};

pub const BF16_SPLIT_STEEL_ALL_KERNELS = BF16_SPLIT_STEEL_KERNELS ++ BF16_SPLIT_REDUCE_KERNELS;

pub const BF16_FULL_STEEL_KERNELS = [_][:0]const u8{
    "steel_attention_bfloat16_bq32_bk32_bd64_bv64_wm4_wn1_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk32_bd64_bv64_wm4_wn1_maskbool_",
    "steel_attention_bfloat16_bq32_bk32_bd72_bv72_wm4_wn1_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk32_bd72_bv72_wm4_wn1_maskbool_",
    "steel_attention_bfloat16_bq32_bk32_bd80_bv80_wm4_wn1_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk32_bd80_bv80_wm4_wn1_maskbool_",
    "steel_attention_bfloat16_bq32_bk32_bd96_bv64_wm4_wn1_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk32_bd96_bv64_wm4_wn1_maskbool_",
    "steel_attention_bfloat16_bq32_bk32_bd96_bv96_wm4_wn1_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk32_bd96_bv96_wm4_wn1_maskbool_",
    "steel_attention_bfloat16_bq32_bk16_bd128_bv128_wm4_wn1_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk16_bd128_bv128_wm4_wn1_maskbool_",
    "steel_attention_bfloat16_bq32_bk16_bd192_bv192_wm4_wn1_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk16_bd192_bv192_wm4_wn1_maskbool_",
    "steel_attention_bfloat16_bq32_bk16_bd256_bv256_wm4_wn2_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk16_bd256_bv256_wm4_wn2_maskbool_",
    "steel_attention_bfloat16_bq32_bk32_bd256_bv256_wm4_wn2_maskbfloat16",
    "steel_attention_bfloat16_bq32_bk32_bd256_bv256_wm4_wn2_maskbool_",
};

const SPLIT_REDUCE_KERNELS = BF16_SPLIT_REDUCE_KERNELS ++ [_][:0]const u8{
    "sdpa_split_reduce_float16_t_64",
    "sdpa_split_reduce_float16_t_72",
    "sdpa_split_reduce_float16_t_80",
    "sdpa_split_reduce_float16_t_96",
    "sdpa_split_reduce_float16_t_128",
    "sdpa_split_reduce_float16_t_192",
    "sdpa_split_reduce_float16_t_256",
    "sdpa_split_reduce_float_64",
    "sdpa_split_reduce_float_72",
    "sdpa_split_reduce_float_80",
    "sdpa_split_reduce_float_96",
    "sdpa_split_reduce_float_128",
    "sdpa_split_reduce_float_192",
    "sdpa_split_reduce_float_256",
};

pub const sdpa_stock_split_contract: op_contract.OpContract(
    StockSplitArg,
    StockSplitRoute,
    u32,
    op_contract.SdpaDims,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockSplitArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockSplitArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .partials = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal_nax = .row_contiguous, .metal_steel = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .sums = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal_nax = .row_contiguous, .metal_steel = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .maxs = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal_nax = .row_contiguous, .metal_steel = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .o = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockSplitArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal_nax = &(.{
            "steel_attention_split_bfloat16_bk32_bd64_wn1",
            "steel_attention_split_bfloat16_bk32_bd96_wn1",
            "steel_attention_split_bfloat16_bk32_bd128_wn1",
            "steel_attention_split_bfloat16_bk32_bd192_wn1",
            "steel_attention_split_bfloat16_bk32_bd256_wn2",
            "steel_attention_split_float16_bk32_bd64_wn1",
            "steel_attention_split_float16_bk32_bd96_wn1",
            "steel_attention_split_float16_bk32_bd128_wn1",
            "steel_attention_split_float16_bk32_bd192_wn1",
            "steel_attention_split_float16_bk32_bd256_wn2",
            "steel_attention_split_float32_bk32_bd64_wn1",
            "steel_attention_split_float32_bk32_bd96_wn1",
            "steel_attention_split_float32_bk32_bd128_wn1",
            "steel_attention_split_float32_bk32_bd192_wn1",
            "steel_attention_split_float32_bk32_bd256_wn2",
        } ++ SPLIT_REDUCE_KERNELS),
        .metal_steel = &(BF16_SPLIT_STEEL_KERNELS ++ .{
            "steel_attention_split_float16_bq32_bk32_bd64_wm4_wn1",
            "steel_attention_split_float16_bq32_bk32_bd72_wm4_wn1",
            "steel_attention_split_float16_bq32_bk32_bd80_wm4_wn1",
            "steel_attention_split_float16_bq32_bk32_bd96_wm4_wn1",
            "steel_attention_split_float16_bq32_bk32_bd128_wm4_wn2",
            "steel_attention_split_float16_bq32_bk32_bd192_wm4_wn2",
            "steel_attention_split_float16_bq32_bk16_bd256_wm4_wn2",
            "steel_attention_split_float16_bq32_bk32_bd256_wm4_wn2",
            "steel_attention_split_float16_bq48_bk32_bd256_wm6_wn1",
            "steel_attention_split_float32_bq32_bk32_bd64_wm4_wn1",
            "steel_attention_split_float32_bq32_bk32_bd72_wm4_wn1",
            "steel_attention_split_float32_bq32_bk32_bd80_wm4_wn1",
            "steel_attention_split_float32_bq32_bk32_bd96_wm4_wn1",
            "steel_attention_split_float32_bq32_bk32_bd128_wm4_wn2",
            "steel_attention_split_float32_bq32_bk32_bd192_wm4_wn2",
            "steel_attention_split_float32_bq32_bk16_bd256_wm4_wn2",
        } ++ SPLIT_REDUCE_KERNELS),
    }),
    .dims = splitDims,
};

pub const StockFullArg = enum(u8) { q, k, v, mask, sinks, o };
pub const StockFullRoute = enum(u8) { metal_nax = 0, metal_steel = 1 };

fn fullDims(
    facts: *const op_contract.Facts(StockFullArg),
    _: void,
) op_contract.Error!op_contract.Need(StockFullArg, op_contract.SdpaDimsAsym) {
    const d = try validateBaseSdpa4DAsym(
        facts.get(.q) orelse return error.InvalidShape,
        facts.get(.k) orelse return error.InvalidShape,
        facts.get(.v) orelse return error.InvalidShape,
        facts.get(.o) orelse return error.InvalidShape,
        facts.get(.sinks),
    );
    return .{
        .dims = d,
        .elems = .init(.{
            .q = d.q_elems,
            .k = d.k_elems,
            .v = d.v_elems,
            .mask = if (facts.get(.mask) != null) 1 else 0,
            .sinks = if (facts.get(.sinks) != null) d.HQ else 0,
            .o = d.o_elems,
        }),
    };
}

pub const sdpa_stock_full_contract: op_contract.OpContract(
    StockFullArg,
    StockFullRoute,
    void,
    op_contract.SdpaDimsAsym,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockFullArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockFullArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .mask = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.any, .dtypes = MASK_ALL_FLOAT_DTYPES, .dtype_as = null, .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockFullArg.q), .layout = .init(.{ .metal_nax = .row_contiguous, .metal_steel = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .o = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = ALL_FLOAT_DTYPES, .dtype_as = @backingInt(StockFullArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal_nax = &.{
            "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbfloat16",
            "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_",
            "steel_attention_bfloat16_bq64_bk32_bd96_bv64_wm4_wn1_maskbfloat16",
            "steel_attention_bfloat16_bq64_bk32_bd96_bv64_wm4_wn1_maskbool_",
            "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbfloat16",
            "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_",
            "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbfloat16",
            "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_",
            "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16",
            "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_",
            "steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbfloat16",
            "steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_",
            "steel_attention_float16_bq64_bk32_bd64_bv64_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_",
            "steel_attention_float16_bq64_bk32_bd96_bv64_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq64_bk32_bd96_bv64_wm4_wn1_maskbool_",
            "steel_attention_float16_bq64_bk32_bd96_bv96_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_",
            "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_",
            "steel_attention_dsplit_float16_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat16",
            "steel_attention_dsplit_float16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_",
            "steel_attention_dsplit_float16_bq32_bk32_bd512_bv512_wm2_wn4_maskfloat16",
            "steel_attention_dsplit_float16_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_",
            "steel_attention_float32_bq64_bk32_bd64_bv64_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_",
            "steel_attention_float32_bq64_bk32_bd96_bv64_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq64_bk32_bd96_bv64_wm4_wn1_maskbool_",
            "steel_attention_float32_bq64_bk32_bd96_bv96_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_",
            "steel_attention_float32_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_",
            "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat32",
            "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_",
            "steel_attention_dsplit_float32_bq32_bk32_bd512_bv512_wm2_wn4_maskfloat32",
            "steel_attention_dsplit_float32_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_",
        },
        .metal_steel = &(BF16_FULL_STEEL_KERNELS ++ .{
            "steel_attention_float16_bq32_bk32_bd64_bv64_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd64_bv64_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk32_bd72_bv72_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd72_bv72_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk32_bd80_bv80_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd80_bv80_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk32_bd96_bv64_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd96_bv64_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk32_bd96_bv96_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd96_bv96_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk16_bd128_bv128_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk16_bd128_bv128_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk16_bd192_bv192_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk16_bd192_bv192_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk16_bd256_bv256_wm4_wn2_maskfloat16",
            "steel_attention_float16_bq32_bk16_bd256_bv256_wm4_wn2_maskbool_",
            "steel_attention_float16_bq32_bk32_bd256_bv256_wm4_wn2_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd256_bv256_wm4_wn2_maskbool_",
            "steel_attention_float32_bq32_bk32_bd64_bv64_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk32_bd64_bv64_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk32_bd72_bv72_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk32_bd72_bv72_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk32_bd80_bv80_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk32_bd80_bv80_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk32_bd96_bv64_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk32_bd96_bv64_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk32_bd96_bv96_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk32_bd96_bv96_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk16_bd128_bv128_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk16_bd128_bv128_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk16_bd192_bv192_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk16_bd192_bv192_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk16_bd256_bv256_wm4_wn2_maskfloat32",
            "steel_attention_float32_bq32_bk16_bd256_bv256_wm4_wn2_maskbool_",
        }),
    }),
    .dims = fullDims,
};

pub fn buildVectorFc(
    has_mask: bool,
    bool_mask: bool,
    csl: bool,
    has_sinks: bool,
    blocks_opt: ?i32,
    window_size: i32,
) device.FnConstants {
    var fc: device.FnConstants = .{};
    fc.putBool(20, has_mask) catch unreachable;
    fc.putBool(21, false) catch unreachable; // query_transposed (q is row-contiguous)
    fc.putBool(22, csl) catch unreachable;
    fc.putBool(23, has_mask and bool_mask) catch unreachable;
    fc.putBool(24, has_mask and !bool_mask) catch unreachable;
    fc.putBool(25, has_sinks) catch unreachable;
    if (blocks_opt) |bl| {
        fc.putInt32(26, bl) catch unreachable;
    }
    fc.putInt32(27, window_size) catch unreachable;
    return fc;
}

/// Representative decode shapes for background pre-warm SDPA 2-pass `blocks` (FC 26):
/// single-token decode at 4K KV length (`vector2Pass1Name` on every Apple Silicon tier,
/// including base/Pro/Phone/Paravirtual where 2-pass activates at `hkv < hq && n_keys >= 4096`).
/// Both `gqa=4` (`blocks=64` on Max `'s'`) and `gqa=8` (`blocks=128` on Max `'s'`) are pre-warmed.
pub const PREWARM_2PASS_GQA: u32 = 4;
pub const PREWARM_2PASS_GQA_WIDE: u32 = 8;
pub const PREWARM_2PASS_QL: u32 = 1;
pub const PREWARM_2PASS_KL: u32 = 4096;

/// Single-owner pre-warm function constants for `sdpa_vector_2pass_1_*` on Apple Silicon
/// architecture tier `arch_char` (`'g'`, `'c'`, `'s'`, `'d'`, `'p'`, `'l'`) and GQA ratio `gqa`.
pub fn prewarmVector2Pass1Fc(arch_char: u8, gqa: u32) device.FnConstants {
    const blocks = stockSdpa2PassBlocks(
        arch_char,
        gqa,
        PREWARM_2PASS_QL,
        PREWARM_2PASS_KL,
        -1,
        false,
    );
    return buildVectorFc(false, false, false, false, @intCast(blocks), -1);
}

pub const ResolvedVector1PassPso = struct {
    pso: Pipeline,
    fc: device.FnConstants,
    fits_1024: bool,
};

/// Resolves the 1-pass `sdpa_vector` pipeline ONCE per call and reports whether it supports
/// 1024 threads/threadgroup (`scaled_dot_product_attention.cpp:756, 787-789`). Callers pass
/// `resolved` straight to `dispatchVector1PassWithPso` to avoid a second cache lookup while
/// keeping `resolved.fc` bound to the pipeline for constant verification.
pub fn resolveVector1PassPso(
    dev: Device,
    cache: *PipelineCache,
    dt: types.DType,
    D: u32,
    V_D: u32,
    csl: bool,
    has_mask: bool,
    bool_mask: bool,
    has_sinks: bool,
    window_size: i32,
    caller: MathCaller,
) Error!ResolvedVector1PassPso {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (window_size == 0 or window_size < -1) return Error.InvalidShape;
    const unit_id = try vectorUnitId(dt);
    const fn_name = try vector1PassName(dt, D, V_D);
    const fc = buildVectorFc(has_mask, bool_mask, csl, has_sinks, null, window_size);
    const pso = try getUnitPso(dev, cache, unit_id, fn_name, caller, &fc);
    return .{
        .pso = pso,
        .fc = fc,
        .fits_1024 = pso.maxTotalThreadsPerThreadgroup() >= 1024,
    };
}

fn verifyVector1PassFcFlags(fc: *const device.FnConstants, has_mask: bool, bool_mask: bool, has_sinks: bool) Error!void {
    const want_bool_mask = has_mask and bool_mask;
    const want_float_mask = has_mask and !bool_mask;
    var saw_mask = false;
    var saw_bmask = false;
    var saw_fmask = false;
    var saw_sinks = false;
    for (fc.slice()) |entry| {
        switch (entry.index) {
            20 => {
                if (entry.kind != .bool or (entry.value != 0) != has_mask) return Error.FnConstParamMismatch;
                saw_mask = true;
            },
            23 => {
                if (entry.kind != .bool or (entry.value != 0) != want_bool_mask) return Error.FnConstParamMismatch;
                saw_bmask = true;
            },
            24 => {
                if (entry.kind != .bool or (entry.value != 0) != want_float_mask) return Error.FnConstParamMismatch;
                saw_fmask = true;
            },
            25 => {
                if (entry.kind != .bool or (entry.value != 0) != has_sinks) return Error.FnConstParamMismatch;
                saw_sinks = true;
            },
            else => {},
        }
    }
    if (!saw_mask or !saw_bmask or !saw_fmask or !saw_sinks) return Error.FnConstParamMismatch;
}

pub fn dispatchVector1PassWithPso(
    dev: Device,
    enc: *Encoder,
    resolved: ResolvedVector1PassPso,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask_opt: ?Tensor,
    sinks_opt: ?Tensor,
    o: Tensor,
    scale: f32,
    m_strides: VectorMaskStrides,
) Error!void {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const facts: op_contract.Facts(StockVec1PArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .mask = if (mask_opt) |m| m.facts() else null,
        .sinks = if (sinks_opt) |sb| sb.facts() else null,
        .o = o.facts(),
    });
    const val = try op_contract.validate(&sdpa_stock_vec1p_contract, .metal, &facts, {});
    const d = val.dims;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const has_mask = (mask_opt != null);
    const bool_mask = if (mask_opt) |m| (m.dtype == .bool_) else false;
    if (has_mask and !bool_mask and mask_opt.?.dtype != q.dtype) return Error.InvalidDType;
    try verifyVector1PassFcFlags(&resolved.fc, has_mask, bool_mask, sinks_opt != null);

    const tg_threads = try ops.mlxRequiredThreadgroupThreads(resolved.pso, 1024);

    const gqa_i32: i32 = @intCast(d.HQ / d.HKV);
    const sk_i32: i32 = std.math.cast(i32, d.SK) orelse return Error.InvalidShape;
    const hq_i32: i32 = std.math.cast(i32, d.HQ) orelse return Error.InvalidShape;
    const k_hs: u64 = @intCast(if (d.HKV == 1) k.strides[0] else k.strides[1]);
    const k_ss: u64 = @intCast(k.strides[2]);
    const v_hs: u64 = @intCast(if (d.HKV == 1) v.strides[0] else v.strides[1]);
    const v_ss: u64 = @intCast(v.strides[2]);
    const bh: u32 = std.math.mul(u32, d.B, d.HQ) catch return Error.InvalidShape;

    const ticket = val.ticket();
    try enc.bindSpecializedPipeline(ticket, resolved.pso, &resolved.fc);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(i32, &gqa_i32, 4);
    try enc.setValue(i32, &sk_i32, 5);
    try enc.setValue(u64, &k_hs, 6);
    try enc.setValue(u64, &k_ss, 7);
    try enc.setValue(u64, &v_hs, 8);
    try enc.setValue(u64, &v_ss, 9);
    try enc.setValue(f32, &scale, 10);
    if (mask_opt) |m| {
        const slot: u32 = if (bool_mask) 11 else 12;
        try enc.setTensorReadOnly(m, slot);
        try enc.setValue(i32, &m_strides.kv_seq, 13);
        try enc.setValue(i32, &m_strides.q_seq, 14);
        try enc.setValue(i32, &m_strides.head, 15);
    }
    if (sinks_opt) |sb| {
        try enc.setTensorReadOnly(sb, 16);
        try enc.setValue(i32, &hq_i32, 17);
    }
    try enc.launchThreadgroups(ticket, .{ bh, d.SQ, 1 }, .{ tg_threads, 1, 1 });
}

pub fn dispatchVector1Pass(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask_opt: ?Tensor,
    sinks_opt: ?Tensor,
    o: Tensor,
    scale: f32,
    csl: bool,
    window_size: i32,
    m_strides: VectorMaskStrides,
    caller: MathCaller,
) Error!void {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (q.ndim != 4 or v.ndim != 4 or q.shape[3] <= 0 or v.shape[3] <= 0) return Error.InvalidShape;
    const has_mask = (mask_opt != null);
    const bool_mask = if (mask_opt) |m| (m.dtype == .bool_) else false;
    const resolved = try resolveVector1PassPso(
        dev,
        cache,
        q.dtype,
        @intCast(q.shape[3]),
        @intCast(v.shape[3]),
        csl,
        has_mask,
        bool_mask,
        sinks_opt != null,
        window_size,
        caller,
    );
    return dispatchVector1PassWithPso(dev, enc, resolved, q, k, v, mask_opt, sinks_opt, o, scale, m_strides);
}

pub fn dispatchVector2Pass(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask_opt: ?Tensor,
    sinks_opt: ?Tensor,
    partial_o: Tensor,
    sums: Tensor,
    maxs: Tensor,
    o: Tensor,
    scale: f32,
    csl: bool,
    blocks: u32,
    use_gqa_p1: bool,
    window_size: i32,
    m_strides: VectorMaskStrides,
    caller: MathCaller,
) Error!void {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (window_size == 0 or window_size < -1) return Error.InvalidShape;
    const facts: op_contract.Facts(StockVec2PArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .mask = if (mask_opt) |m| m.facts() else null,
        .sinks = if (sinks_opt) |sb| sb.facts() else null,
        .partial_o = partial_o.facts(),
        .sums = sums.facts(),
        .maxs = maxs.facts(),
        .o = o.facts(),
    });
    const val = try op_contract.validate(&sdpa_stock_vec2p_contract, .metal, &facts, blocks);
    const d = val.dims;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const gqa: u32 = d.HQ / d.HKV;
    const has_mask = (mask_opt != null);
    const bool_mask = if (mask_opt) |m| (m.dtype == .bool_) else false;
    if (has_mask and !bool_mask and mask_opt.?.dtype != q.dtype) return Error.InvalidDType;
    const has_sinks = (sinks_opt != null);

    const sk_i32: i32 = std.math.cast(i32, d.SK) orelse return Error.InvalidShape;
    const blocks_i32: i32 = std.math.cast(i32, blocks) orelse return Error.InvalidShape;
    const k_hs: u64 = @intCast(if (d.HKV == 1) k.strides[0] else k.strides[1]);
    const k_ss: u64 = @intCast(k.strides[2]);
    const v_hs: u64 = @intCast(if (d.HKV == 1) v.strides[0] else v.strides[1]);
    const v_ss: u64 = @intCast(v.strides[2]);
    const bh: u32 = std.math.mul(u32, d.B, d.HQ) catch return Error.InvalidShape;

    const unit_id = try vectorUnitId(q.dtype);
    const p2_name = try vector2Pass2Name(q.dtype, d.V_D);
    const pso2 = try getUnitPso(dev, cache, unit_id, p2_name, caller, &.none);
    const p2_tg = try ops.mlxRequiredThreadgroupThreads(pso2, 1024);

    const ticket = val.ticket();

    if (use_gqa_p1 and !has_mask and !has_sinks and window_size <= 0 and d.SQ == 1) {
        if (vector2Pass1GqaName(q.dtype, gqa, d.D, d.V_D)) |gqa_name| {
            const pso1 = try getUnitPso(dev, cache, unit_id, gqa_name, caller, &.none);
            try enc.bindPipeline(ticket, pso1);
            try enc.setTensorReadOnly(q, 0);
            try enc.setTensorReadOnly(k, 1);
            try enc.setTensorReadOnly(v, 2);
            try enc.setTensor(partial_o, 3);
            try enc.setTensor(sums, 4);
            try enc.setTensor(maxs, 5);
            try enc.setValue(i32, &sk_i32, 7);
            try enc.setValue(u64, &k_hs, 8);
            try enc.setValue(u64, &k_ss, 9);
            try enc.setValue(u64, &v_hs, 10);
            try enc.setValue(u64, &v_ss, 11);
            try enc.setValue(f32, &scale, 12);
            try enc.launchThreadgroups(ticket, .{ d.HKV, d.B, blocks }, .{ 32, gqa, 1 });
            if (enc.recorder == null) enc.memoryBarrierBuffers();

            try enc.bindPipeline(ticket, pso2);
            try enc.setTensorReadOnly(partial_o, 0);
            try enc.setTensorReadOnly(sums, 1);
            try enc.setTensorReadOnly(maxs, 2);
            try enc.setTensor(o, 3);
            try enc.setValue(i32, &blocks_i32, 4);
            try enc.launchThreadgroups(ticket, .{ bh, d.SQ, 1 }, .{ p2_tg, 1, 1 });
            return;
        }
    }

    const fc = buildVectorFc(has_mask, bool_mask, csl, has_sinks, blocks_i32, window_size);
    const req_threads: u32 = 32 * gqa * d.SQ;
    const p1_name = try vector2Pass1Name(q.dtype, d.D, d.V_D);
    var pso1 = try getUnitPso(dev, cache, unit_id, p1_name, caller, &fc);
    if (req_threads > pso1.maxTotalThreadsPerThreadgroup()) {
        if (vector2Pass1Tk1Name(q.dtype, d.D, d.V_D)) |tk1_name| {
            pso1 = try getUnitPso(dev, cache, unit_id, tk1_name, caller, &fc);
        }
    }
    _ = try ops.mlxRequiredThreadgroupThreads(pso1, req_threads);

    try enc.bindSpecializedPipeline(ticket, pso1, &fc);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(partial_o, 3);
    try enc.setTensor(sums, 4);
    try enc.setTensor(maxs, 5);
    try enc.setValue(i32, &sk_i32, 7);
    try enc.setValue(u64, &k_hs, 8);
    try enc.setValue(u64, &k_ss, 9);
    try enc.setValue(u64, &v_hs, 10);
    try enc.setValue(u64, &v_ss, 11);
    try enc.setValue(f32, &scale, 12);
    if (mask_opt) |m| {
        const slot: u32 = if (bool_mask) 13 else 14;
        try enc.setTensorReadOnly(m, slot);
        try enc.setValue(i32, &m_strides.kv_seq, 15);
        try enc.setValue(i32, &m_strides.q_seq, 16);
        try enc.setValue(i32, &m_strides.head, 17);
    }
    if (sinks_opt) |sb| {
        try enc.setTensorReadOnly(sb, 18);
    }
    try enc.launchThreadgroups(ticket, .{ d.HKV, d.B, blocks }, .{ 32, gqa, d.SQ });
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    try enc.bindPipeline(ticket, pso2);
    try enc.setTensorReadOnly(partial_o, 0);
    try enc.setTensorReadOnly(sums, 1);
    try enc.setTensorReadOnly(maxs, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(i32, &blocks_i32, 4);
    try enc.launchThreadgroups(ticket, .{ bh, d.SQ, 1 }, .{ p2_tg, 1, 1 });
}

pub fn dispatchSplit(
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
    is_nax: bool,
    blocks: u32,
    split_blocks: u32,
    row_groups: u32,
    bq: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    caller: MathCaller,
) Error!void {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (is_nax and !dev.info.supportsNax()) return Error.UnsupportedOperation;
    const route: StockSplitRoute = if (is_nax) .metal_nax else .metal_steel;
    const facts: op_contract.Facts(StockSplitArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .partials = partials.facts(),
        .sums = sums.facts(),
        .maxs = maxs.facts(),
        .o = o.facts(),
    });
    const val = try op_contract.validate(&sdpa_stock_split_contract, route, &facts, blocks);
    const d = val.dims;
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const gqa: u32 = d.HQ / d.HKV;
    const nk: u32 = ceilDiv(d.SK, bk);
    const nk_aligned: u32 = d.SK / bk;
    const kl_rem: u32 = d.SK - nk_aligned * bk;
    const sk_i32 = std.math.cast(i32, d.SK) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, d.SQ) orelse return Error.InvalidShape;

    const params: SteelAttnParams = .{
        .B = std.math.cast(i32, d.B) orelse return Error.InvalidShape,
        .H = std.math.cast(i32, d.HQ) orelse return Error.InvalidShape,
        .D = @intCast(d.D),
        .qL = sq_i32,
        .kL = sk_i32,
        .gqa_factor = @intCast(gqa),
        .scale = scale,
        .NQ = 1,
        .NK = @intCast(nk),
        .NQ_aligned = 0,
        .NK_aligned = @intCast(nk_aligned),
        .qL_rem = sq_i32,
        .kL_rem = @intCast(kl_rem),
        .qL_off = sk_i32 - sq_i32,
        .Q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
        .K_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
        .V_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
        .O_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };

    var fc: device.FnConstants = .{};
    fc.putBool(201, kl_rem == 0) catch unreachable;
    fc.putBool(301, is_causal) catch unreachable;

    const p1_unit = try steelUnitId(q.dtype, is_nax);
    const p1_name = if (is_nax)
        try splitNaxName(q.dtype, d.D)
    else
        try splitSteelName(q.dtype, bq, bk, d.D, wm, wn);
    const pso1 = try getUnitPso(dev, cache, p1_unit, p1_name, caller, &fc);

    const p2_unit = try vectorUnitId(q.dtype);
    const p2_name = try splitReduceName(q.dtype, d.D);
    const pso2 = try getUnitPso(dev, cache, p2_unit, p2_name, caller, &.none);

    const split_blocks_i32 = std.math.cast(i32, split_blocks) orelse return Error.InvalidShape;
    const blocks_i32 = std.math.cast(i32, blocks) orelse return Error.InvalidShape;
    const o_strides: [3]i64 = .{ o.strides[0], o.strides[1], o.strides[2] };

    const ticket = val.ticket();
    try enc.bindSpecializedPipeline(ticket, pso1, &fc);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(partials, 3);
    try enc.setTensor(sums, 4);
    try enc.setTensor(maxs, 5);
    try enc.setValue(SteelAttnParams, &params, 6);
    try enc.setValue(i32, &split_blocks_i32, 7);
    try enc.launchThreadgroups(ticket, .{ blocks * row_groups, d.HKV, d.B }, .{ 32, wm * wn, 1 });
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    try enc.bindPipeline(ticket, pso2);
    try enc.setTensorReadOnly(partials, 0);
    try enc.setTensorReadOnly(sums, 1);
    try enc.setTensorReadOnly(maxs, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(i32, &blocks_i32, 4);
    try enc.setValue([3]i64, &o_strides, 5);
    try enc.launchThreadgroups(ticket, .{ d.SQ, d.HQ, d.B }, .{ 32, 1, 1 });
}

pub fn dispatchFull(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask_opt: ?Tensor,
    mask_strides: [3]i64,
    sinks_opt: ?Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    window_size: i32,
    is_nax: bool,
    bq: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    caller: MathCaller,
) Error!void {
    return dispatchFullWithBacking(dev, cache, enc, q, k, v, mask_opt, mask_strides, sinks_opt, o, scale, is_causal, window_size, is_nax, bq, bk, wm, wn, 0, 0, caller);
}

pub fn buildFullFc(
    align_q: bool,
    align_k: bool,
    has_mask: bool,
    is_causal: bool,
    has_sinks: bool,
    save_lse: bool,
    window_size: i32,
) device.FnConstants {
    var fc: device.FnConstants = .{};
    fc.putBool(200, align_q) catch unreachable;
    fc.putBool(201, align_k) catch unreachable;
    fc.putBool(300, has_mask) catch unreachable;
    fc.putBool(301, is_causal) catch unreachable;
    fc.putBool(302, has_sinks) catch unreachable;
    fc.putBool(303, save_lse) catch unreachable;
    fc.putInt32(304, window_size) catch unreachable;
    return fc;
}

pub fn dispatchFullWithBacking(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask_opt: ?Tensor,
    mask_strides: [3]i64,
    sinks_opt: ?Tensor,
    o: Tensor,
    scale: f32,
    is_causal: bool,
    window_size: i32,
    is_nax: bool,
    bq: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    k_avail_bytes: u64,
    v_avail_bytes: u64,
    caller: MathCaller,
) Error!void {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (is_nax and !dev.info.supportsNax()) return Error.UnsupportedOperation;
    if (window_size == 0 or window_size < -1) return Error.InvalidShape;
    const route: StockFullRoute = if (is_nax) .metal_nax else .metal_steel;
    const facts: op_contract.Facts(StockFullArg) = .init(.{
        .q = q.facts(),
        .k = k.facts(),
        .v = v.facts(),
        .mask = if (mask_opt) |m| m.facts() else null,
        .sinks = if (sinks_opt) |sb| sb.facts() else null,
        .o = o.facts(),
    });
    const val = try op_contract.validate(&sdpa_stock_full_contract, route, &facts, {});
    const d = val.dims;

    const has_mask = (mask_opt != null);
    const bool_mask = if (mask_opt) |m| (m.dtype == .bool_) else false;
    if (has_mask and !bool_mask and mask_opt.?.dtype != q.dtype) return Error.InvalidDType;
    const has_sinks = (sinks_opt != null);

    const fn_name = try resolveFullKernel(is_nax, q.dtype, d.D, d.V_D, bool_mask, bq, bk, wm, wn);
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const nq: u32 = ceilDiv(d.SQ, bq);
    const nk: u32 = ceilDiv(d.SK, bk);
    const nq_aligned: u32 = d.SQ / bq;
    const nk_aligned: u32 = d.SK / bk;
    const ql_rem: u32 = d.SQ - nq_aligned * bq;
    const kl_rem: u32 = d.SK - nk_aligned * bk;

    // Stock MLX `scaled_dot_product_attention.cpp:276-298`: for causal unmasked split-d NAX
    // (D == 256 or 512), widen kL to a multiple of bk (`align_K = true`) when K and V have
    // backing rows past kL (e.g. a sliced chunked KV cache buffer).
    const is_dsplit = is_nax and (d.D == 256 or d.D == 512);
    const padded_sk: u32 = std.math.mul(u32, nk, bk) catch return Error.InvalidShape;
    const has_backing_rows = is_dsplit and is_causal and !has_mask and window_size <= 0 and
        kl_rem != 0 and
        tensorHasBackingRows(k, k_avail_bytes, padded_sk) and
        tensorHasBackingRows(v, v_avail_bytes, padded_sk);
    const eff_sk: u32 = if (has_backing_rows) padded_sk else d.SK;
    const eff_nk_aligned: u32 = if (has_backing_rows) nk else nk_aligned;
    const eff_kl_rem: u32 = if (has_backing_rows) 0 else kl_rem;

    const sk_i32 = std.math.cast(i32, d.SK) orelse return Error.InvalidShape;
    const eff_sk_i32 = std.math.cast(i32, eff_sk) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, d.SQ) orelse return Error.InvalidShape;

    const params: SteelAttnParams = .{
        .B = std.math.cast(i32, d.B) orelse return Error.InvalidShape,
        .H = std.math.cast(i32, d.HQ) orelse return Error.InvalidShape,
        .D = @intCast(d.D),
        .qL = sq_i32,
        .kL = eff_sk_i32,
        .gqa_factor = @intCast(d.HQ / d.HKV),
        .scale = scale,
        .NQ = @intCast(nq),
        .NK = @intCast(nk),
        .NQ_aligned = @intCast(nq_aligned),
        .NK_aligned = @intCast(eff_nk_aligned),
        .qL_rem = @intCast(ql_rem),
        .kL_rem = @intCast(eff_kl_rem),
        .qL_off = sk_i32 - sq_i32,
        .Q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
        .K_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
        .V_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
        .O_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };

    const fc = buildFullFc(ql_rem == 0, eff_kl_rem == 0, has_mask, is_causal, has_sinks, false, window_size);

    const unit_id = try steelUnitId(q.dtype, is_nax);
    const pso = try getUnitPso(dev, cache, unit_id, fn_name, caller, &fc);

    const ticket = val.ticket();
    try enc.bindSpecializedPipeline(ticket, pso, &fc);
    try enc.setTensorReadOnly(q, 0);
    try enc.setTensorReadOnly(k, 1);
    try enc.setTensorReadOnly(v, 2);
    try enc.setTensor(o, 3);
    try enc.setValue(SteelAttnParams, &params, 4);
    if (mask_opt) |m| {
        const mp: SteelAttnMaskParams = .{ .M_strides = mask_strides };
        try enc.setValue(SteelAttnMaskParams, &mp, 5);
        try enc.setTensorReadOnly(m, 6);
    }
    if (sinks_opt) |sb| {
        try enc.setTensorReadOnly(sb, 7);
    }
    try enc.launchThreadgroups(ticket, .{ nq, d.HQ, d.B }, .{ 32, wm, wn });
}

pub const DispatchFusedOpts = struct {
    mask: ?Tensor = null,
    /// For `.full_nax` / `.full_steel`: `{ M_sb, M_sh, M_sq }`.
    full_mask_strides: [3]i64 = .{ 0, 0, 0 },
    /// For `.vector_1pass` / `.vector_2pass`: signed `{ kv_seq, q_seq, head }`.
    vector_mask_strides: VectorMaskStrides = .{},
    sinks: ?Tensor = null,
    scratch: [3]?Tensor = .{ null, null, null },
    /// For `.full_nax_pad96`: `{ q_pad, k_pad, v_pad, o_pad }` sized by `scratchForPad96`.
    pad96_scratch: [4]?Tensor = .{ null, null, null, null },
    is_causal: bool = false,
    window_size: i32 = -1,
    k_avail_bytes: u64 = 0,
    v_avail_bytes: u64 = 0,
    caller: MathCaller = .mlx_abi,
};

fn tensorsOverlapBytes(a: Tensor, b: Tensor) bool {
    const ab = a.mtlBuf() orelse return false;
    const bb = b.mtlBuf() orelse return false;
    if (ab != bb) return false;
    const a_len = a.nbytes();
    const b_len = b.nbytes();
    if (a_len == 0 or b_len == 0) return false;
    const a_off = a.byteOffset();
    const b_off = b.byteOffset();
    const a_end = std.math.add(usize, a_off, a_len) catch return true;
    const b_end = std.math.add(usize, b_off, b_len) catch return true;
    return a_off < b_end and b_off < a_end;
}

fn reinterpretAsContigBf16(t: Tensor) Error!Tensor {
    const n = t.elemCount();
    const n_i32 = std.math.cast(i32, n) orelse return Error.InvalidShape;
    var view = t;
    view.dtype = .bfloat16;
    view.ndim = 1;
    view.shape = @splat(0);
    view.strides = @splat(0);
    view.shape[0] = n_i32;
    view.strides[0] = 1;
    return view;
}

fn view2dRows(t: Tensor, rows: u64, cols: u32, row_stride: i64) Error!Tensor {
    const r_i32 = std.math.cast(i32, rows) orelse return Error.InvalidShape;
    const c_i32 = std.math.cast(i32, cols) orelse return Error.InvalidShape;
    var view = t;
    view.ndim = 2;
    view.shape = @splat(0);
    view.strides = @splat(0);
    view.shape[0] = r_i32;
    view.shape[1] = c_i32;
    view.strides[0] = row_stride;
    view.strides[1] = 1;
    return view;
}

/// Returns true iff a 4D tensor `[B, H, L, D]` has head-inner transposed strides
/// (physically contiguous `[B, L, H, D]`, e.g. `x.reshape(B, L, H, D).transpose(0, 2, 1, 3)`).
pub fn isHeadInnerTransposed4D(shape: [4]i32, strides: [4]i64) bool {
    const B = shape[0];
    const H = shape[1];
    const L = shape[2];
    const D = shape[3];
    if (B <= 0 or H <= 0 or L <= 0 or D <= 0) return false;
    if (strides[3] != 1) return false;
    if (H > 1 and strides[1] != @as(i64, D)) return false;
    if (L > 1 and strides[2] != @as(i64, H) * @as(i64, D)) return false;
    if (B > 1 and strides[0] != @as(i64, H) * @as(i64, L) * @as(i64, D)) return false;
    return true;
}

fn placePad96Operand(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    src: Tensor,
    pad: Tensor,
    transposed: bool,
    B: u32,
    H: u32,
    L: u32,
    D: u32,
    pad_to: u32,
    caller: MathCaller,
) Error!Tensor {
    if (!transposed) {
        try ops.placeLastDimU16WithCaller(dev, cache, enc, src, pad, caller);
        return pad;
    }
    const rows = @as(u64, B) * @as(u64, H) * @as(u64, L);
    const src_2d = try view2dRows(src, rows, D, @as(i64, D));
    const pad_2d = try view2dRows(pad, rows, pad_to, @as(i64, pad_to));
    try ops.placeLastDimU16WithCaller(dev, cache, enc, src_2d, pad_2d, caller);
    const pad_i64: i64 = @intCast(pad_to);
    var pad_sdpa = pad;
    pad_sdpa.strides[0] = @as(i64, H) * @as(i64, L) * pad_i64;
    pad_sdpa.strides[1] = pad_i64;
    pad_sdpa.strides[2] = @as(i64, H) * pad_i64;
    pad_sdpa.strides[3] = 1;
    return pad_sdpa;
}

/// Dispatches Stock MLX's `.full_nax_pad96` attention path (`D in {72, 80}`, `bf16`/`f16`,
/// non-causal, unmasked, no sinks, NAX Metal 4.0) inside one command encoder using caller-supplied
/// `pad96_scratch` (`{ q_pad, k_pad, v_pad, o_pad }` from `scratchForPad96`).
/// Accepts either row-contiguous `[B, H, L, D]` or head-inner transposed (`{H*L*D, D, H*D, 1}`)
/// layouts independently on `q`, `k`, `v`, and `o`.
pub fn dispatchFullPad96(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    pad96_scratch: [4]Tensor,
    window_size: i32,
    caller: MathCaller,
) Error!void {
    return dispatchFullPad96WithParams(dev, cache, enc, q, k, v, o, scale, pad96_scratch, window_size, FULL_NAX_PAD96_PARAMS, caller);
}

fn dispatchFullPad96WithParams(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    pad96_scratch: [4]Tensor,
    window_size: i32,
    p96: FullNaxPad96Params,
    caller: MathCaller,
) Error!void {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) return Error.UnsupportedOperation;
    if (p96.pad_to != FULL_NAX_PAD96_PARAMS.pad_to) return Error.InvalidShape;
    if (window_size == 0 or window_size < -1) return Error.InvalidShape;
    if (q.dtype != .bfloat16 and q.dtype != .float16) return Error.InvalidDType;
    if (k.dtype != q.dtype or v.dtype != q.dtype or o.dtype != q.dtype) return Error.InvalidDType;
    _ = try resolveFullKernel(true, q.dtype, p96.pad_to, p96.pad_to, false, p96.bq, p96.bk, p96.wm, p96.wn);
    if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or o.ndim != 4) return Error.InvalidShape;

    const B = std.math.cast(u32, q.shape[0]) orelse return Error.InvalidShape;
    const HQ = std.math.cast(u32, q.shape[1]) orelse return Error.InvalidShape;
    const SQ = std.math.cast(u32, q.shape[2]) orelse return Error.InvalidShape;
    const D = std.math.cast(u32, q.shape[3]) orelse return Error.InvalidShape;
    const HKV = std.math.cast(u32, k.shape[1]) orelse return Error.InvalidShape;
    const SK = std.math.cast(u32, k.shape[2]) orelse return Error.InvalidShape;
    if (D != 72 and D != 80) return Error.InvalidShape;
    if (HQ == 0 or HKV == 0 or (HQ % HKV) != 0) return Error.InvalidShape;
    if (k.shape[0] != q.shape[0] or k.shape[3] != q.shape[3]) return Error.InvalidShape;
    if (v.shape[0] != q.shape[0] or v.shape[1] != k.shape[1] or v.shape[2] != k.shape[2] or v.shape[3] != q.shape[3]) return Error.InvalidShape;
    if (o.shape[0] != q.shape[0] or o.shape[1] != q.shape[1] or o.shape[2] != q.shape[2] or o.shape[3] != q.shape[3]) return Error.InvalidShape;

    const q_contig = q.isRowContiguous();
    const q_transposed = !q_contig and isHeadInnerTransposed4D(q.shape[0..4].*, q.strides[0..4].*);
    const k_contig = k.isRowContiguous();
    const k_transposed = !k_contig and isHeadInnerTransposed4D(k.shape[0..4].*, k.strides[0..4].*);
    const v_contig = v.isRowContiguous();
    const v_transposed = !v_contig and isHeadInnerTransposed4D(v.shape[0..4].*, v.strides[0..4].*);
    const o_contig = o.isRowContiguous();
    const o_transposed = !o_contig and isHeadInnerTransposed4D(o.shape[0..4].*, o.strides[0..4].*);
    if ((!q_contig and !q_transposed) or (!k_contig and !k_transposed) or (!v_contig and !v_transposed) or (!o_contig and !o_transposed)) {
        return Error.InvalidShape;
    }

    const io_bufs = [_]Tensor{ q, k, v, o };
    for (io_bufs) |io| {
        if (!op_contract.isByteOffsetAligned(io.facts(), 2)) return Error.InvalidShape;
    }

    const q_pad = pad96_scratch[0];
    const k_pad = pad96_scratch[1];
    const v_pad = pad96_scratch[2];
    const o_pad = pad96_scratch[3];
    const expected = try scratchForPad96(q.dtype, B, HQ, HKV, SQ, SK);
    for (pad96_scratch, expected) |s, exp| {
        if (s.dtype != exp.dtype or s.ndim != 4 or !s.isRowContiguous()) return Error.InvalidShape;
        if (!op_contract.isByteOffsetAligned(s.facts(), 2)) return Error.InvalidShape;
        for (0..4) |d_idx| {
            if (s.shape[d_idx] != exp.dims[d_idx]) return Error.InvalidShape;
        }
    }

    // Fail-closed aliasing check: scratch buffers must be pairwise disjoint and disjoint from q, k, v, o;
    // output `o` must not overlap `q, k, v`.
    for (0..4) |i| {
        for (i + 1..4) |j| {
            if (tensorsOverlapBytes(pad96_scratch[i], pad96_scratch[j])) return Error.InvalidShape;
        }
        for (io_bufs) |io| {
            if (tensorsOverlapBytes(pad96_scratch[i], io)) return Error.InvalidShape;
        }
    }
    if (tensorsOverlapBytes(o, q) or tensorsOverlapBytes(o, k) or tensorsOverlapBytes(o, v)) return Error.InvalidShape;

    if (B == 0 or SQ == 0 or SK == 0) return;

    const pad_i64: i64 = @intCast(p96.pad_to);

    // 1. Zero-fill q_pad, k_pad, v_pad (0x0000 is exact +0.0 for both bf16 and f16).
    try ops.fillBf16WithCaller(dev, cache, enc, try reinterpretAsContigBf16(q_pad), 0.0, caller);
    try ops.fillBf16WithCaller(dev, cache, enc, try reinterpretAsContigBf16(k_pad), 0.0, caller);
    try ops.fillBf16WithCaller(dev, cache, enc, try reinterpretAsContigBf16(v_pad), 0.0, caller);
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    // 2. Place q, k, v into [..., 0..D) of q_pad, k_pad, v_pad (preserving transposed layout without extra copy).
    const q_pad_sdpa = try placePad96Operand(dev, cache, enc, q, q_pad, q_transposed, B, HQ, SQ, D, p96.pad_to, caller);
    const k_pad_sdpa = try placePad96Operand(dev, cache, enc, k, k_pad, k_transposed, B, HKV, SK, D, p96.pad_to, caller);
    const v_pad_sdpa = try placePad96Operand(dev, cache, enc, v, v_pad, v_transposed, B, HKV, SK, D, p96.pad_to, caller);
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    // 3. Run Stock MLX NAX Flash Attention at D=pad_to with original `scale = 1/sqrt(D)`.
    var o_pad_sdpa = o_pad;
    if (o_transposed) {
        o_pad_sdpa.strides[0] = @as(i64, HQ) * @as(i64, SQ) * pad_i64;
        o_pad_sdpa.strides[1] = pad_i64;
        o_pad_sdpa.strides[2] = @as(i64, HQ) * pad_i64;
        o_pad_sdpa.strides[3] = 1;
    }
    try dispatchFull(dev, cache, enc, q_pad_sdpa, k_pad_sdpa, v_pad_sdpa, null, .{ 0, 0, 0 }, null, o_pad_sdpa, scale, false, window_size, true, p96.bq, p96.bk, p96.wm, p96.wn, caller);
    if (enc.recorder == null) enc.memoryBarrierBuffers();

    // 4. Slice [..., 0..D) of o_pad into o (identical 2D row layout for both contiguous and head-inner transposed o).
    const total_rows = @as(u64, B) * @as(u64, HQ) * @as(u64, SQ);
    const o_pad_2d = try view2dRows(o_pad, total_rows, D, pad_i64);
    const o_2d = try view2dRows(o, total_rows, D, @as(i64, D));
    try ops.copyStridedWithCaller(dev, cache, enc, o_pad_2d, o_2d, caller);
}

/// Single fused Metal dispatcher for any plan returned by `plan(...)` (`#1302`).
/// Shared by stand-in hooks and tests so every fused Stock MLX variant runs through the exact same
/// vendored kernels as `mlx_fast_scaled_dot_product_attention`.
/// Refuses multi-op / non-fused plans (`.unfused`, `.full_blocked_d512`, `.refuse_force_fused`,
/// `.unavailable`) with `Error.UnsupportedOperation`; `.full_nax_pad96` dispatches through
/// `dispatchFullPad96` when `opts.pad96_scratch` is supplied.
pub fn dispatchFused(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    p: StockSdpaPlan,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    scale: f32,
    opts: DispatchFusedOpts,
) Error!void {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    switch (p) {
        .refuse_force_fused, .unfused, .full_blocked_d512, .unavailable => return Error.UnsupportedOperation,
        .full_nax_pad96 => |p96| {
            if (opts.is_causal or opts.mask != null or opts.sinks != null) return Error.UnsupportedOperation;
            const q_pad = opts.pad96_scratch[0] orelse return Error.InvalidShape;
            const k_pad = opts.pad96_scratch[1] orelse return Error.InvalidShape;
            const v_pad = opts.pad96_scratch[2] orelse return Error.InvalidShape;
            const o_pad = opts.pad96_scratch[3] orelse return Error.InvalidShape;
            return dispatchFullPad96WithParams(dev, cache, enc, q, k, v, o, scale, .{ q_pad, k_pad, v_pad, o_pad }, opts.window_size, p96, opts.caller);
        },
        .vector_1pass => |v1| {
            if (q.ndim != 4 or v.ndim != 4 or q.shape[3] <= 0 or v.shape[3] <= 0) return Error.InvalidShape;
            const has_mask = (opts.mask != null);
            const bool_mask = if (opts.mask) |m| (m.dtype == .bool_) else false;
            const resolved = try resolveVector1PassPso(
                dev,
                cache,
                q.dtype,
                @intCast(q.shape[3]),
                @intCast(v.shape[3]),
                v1.csl,
                has_mask,
                bool_mask,
                opts.sinks != null,
                opts.window_size,
                opts.caller,
            );
            if (!resolved.fits_1024) return Error.UnsupportedOperation;
            return dispatchVector1PassWithPso(dev, enc, resolved, q, k, v, opts.mask, opts.sinks, o, scale, opts.vector_mask_strides);
        },
        .vector_2pass => |v2| {
            const s0 = opts.scratch[0] orelse return Error.InvalidShape;
            const s1 = opts.scratch[1] orelse return Error.InvalidShape;
            const s2 = opts.scratch[2] orelse return Error.InvalidShape;
            return dispatchVector2Pass(dev, cache, enc, q, k, v, opts.mask, opts.sinks, s0, s1, s2, o, scale, v2.csl, v2.blocks, v2.use_gqa_p1, opts.window_size, opts.vector_mask_strides, opts.caller);
        },
        .split_nax => |sn| {
            if (opts.mask != null or opts.sinks != null or opts.window_size > 0) return Error.UnsupportedOperation;
            const s0 = opts.scratch[0] orelse return Error.InvalidShape;
            const s1 = opts.scratch[1] orelse return Error.InvalidShape;
            const s2 = opts.scratch[2] orelse return Error.InvalidShape;
            return dispatchSplit(dev, cache, enc, q, k, v, s0, s1, s2, o, scale, opts.is_causal, true, sn.blocks, sn.split_blocks, sn.row_groups, 16, sn.bk, 1, sn.wn, opts.caller);
        },
        .split_steel => |sp| {
            if (opts.mask != null or opts.sinks != null or opts.window_size > 0) return Error.UnsupportedOperation;
            const s0 = opts.scratch[0] orelse return Error.InvalidShape;
            const s1 = opts.scratch[1] orelse return Error.InvalidShape;
            const s2 = opts.scratch[2] orelse return Error.InvalidShape;
            return dispatchSplit(dev, cache, enc, q, k, v, s0, s1, s2, o, scale, opts.is_causal, false, sp.blocks, sp.split_blocks, sp.row_groups, sp.bq, sp.bk, sp.wm, sp.wn, opts.caller);
        },
        .full_nax => |fnx| {
            return dispatchFullWithBacking(dev, cache, enc, q, k, v, opts.mask, opts.full_mask_strides, opts.sinks, o, scale, opts.is_causal, opts.window_size, true, fnx.bq, fnx.bk, fnx.wm, fnx.wn, opts.k_avail_bytes, opts.v_avail_bytes, opts.caller);
        },
        .full_steel => |fs| {
            return dispatchFullWithBacking(dev, cache, enc, q, k, v, opts.mask, opts.full_mask_strides, opts.sinks, o, scale, opts.is_causal, opts.window_size, false, fs.bq, fs.bk, fs.wm, fs.wn, opts.k_avail_bytes, opts.v_avail_bytes, opts.caller);
        },
    }
}
