//! Vendored Stock MLX 0.33.0 SDPA Decision Owner & Float16/Float32 Metal Dispatchers
//! (`#1345 PR 2`, `#1356`, `#1369`, `#579`).
//!
//! Architecture (two strict layers):
//!   Layer 1 — Pure 1:1 port of Apple MLX 0.33.0 `scaled_dot_product_attention.cpp`
//!     (`visibleKeys`, `stockSdpa2PassBlocks`, `stockUseNaxSplit`, `stockUseSplit`,
//!      `stockHasFusedKernel`, `stockUseFallback`, `chooseStockSdpa`).
//!     Covers `float16`, `bfloat16`, and `float32` uniformly with zero device-probing side effects.
//!   Layer 2 — Quicksilver `op_contract`-validated Metal dispatchers mapping `StockSdpaChoice`
//!     onto the verbatim vendored Stock MLX 0.33.0 kernels in `packages/mlx_stock_metal/`:
//!       - `sdpa_vector.h` (`sdpa_vector`, `sdpa_vector_2pass_1`, `sdpa_vector_2pass_1_gqa`,
//!         `sdpa_vector_2pass_2`, `sdpa_split_reduce`)
//!       - `steel/attn/kernels/steel_attention_nax.h` (`attention_nax`, `attention_nax_dsplit`,
//!         `attention_split_nax`)
//!       - `steel/attn/kernels/steel_attention.h` (`attention`, `attention_split` — non-NAX Metal 3.2)
//!
//! Pipeline math mode is owned by `types.resolvePrimaryMode(caller, .mlx_safe)` (resolves to
//! `.mlx_stock` under `MathCaller.mlx_abi`, matching Stock MLX's `-fno-fast-math` AOT build).

const std = @import("std");
const op_contract = @import("op_contract");
const types = @import("types.zig");
const device = @import("device.zig");
const encoder = @import("encoder.zig");
const ops = @import("ops.zig");
const metal_units = @import("metal_units");

const Error = types.Error;
const Tensor = types.Tensor;
const Device = device.Device;
const MathCaller = types.MathCaller;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const ceilDiv = types.ceilDiv;

// ══════════════════════════════════════════════════════════════════════════════
// Layer 1: Pure Stock MLX 0.33.0 Decision Functions
// ══════════════════════════════════════════════════════════════════════════════

pub const StockSdpaCall = struct {
    dtype: types.DType,
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    is_causal: bool,
    has_arr_mask: bool,
    has_sinks: bool,
    window_size: i32,
    force_fused: bool,
    supports_nax: bool,
    /// Stock MLX `env::enable_tf32()` default (`mlx/utils.h:193`) is `true`.
    enable_tf32: bool = true,
    /// Apple Silicon generation (`13` = M1, `14` = M2, `15` = M3, `16` = M4, `17` = M5; `0` = unknown/PV).
    arch_gen: u32,
    /// Trailing letter of `MTLDevice.architecture.name` (`'g'` base, `'p'` Pro, `'s'` Max, `'d'` Ultra, `0` unknown/PV).
    arch_size: u8,
};

pub const StockSdpaChoice = union(enum) {
    refuse_force_fused,
    unfused,
    split_nax: struct {
        blocks: u32,
        split_blocks: u32,
        row_groups: u32,
        bk: u32,
        wn: u32,
    },
    split_steel: struct {
        blocks: u32,
        split_blocks: u32,
        row_groups: u32,
        bq: u32,
        bk: u32,
        wm: u32,
        wn: u32,
    },
    vector_1pass: struct {
        csl: bool,
        fallback_2pass_blocks: u32,
    },
    vector_2pass: struct {
        csl: bool,
        blocks: u32,
        use_gqa_p1: bool,
    },
    full_nax: struct {
        bq: u32,
        bk: u32,
        wm: u32,
        wn: u32,
        dsplit: bool,
    },
    full_steel: struct {
        bq: u32,
        bk: u32,
        wm: u32,
        wn: u32,
    },
};

/// Upper bound on the number of keys one query reads (`scaled_dot_product_attention.cpp:694-700`).
pub fn visibleKeys(sk: u32, sq: u32, window_size: i32, csl: bool) u32 {
    if (window_size <= 0) return sk;
    const w: u64 = @intCast(window_size);
    const span: u64 = if (csl) w else 2 * w;
    const vis: u64 = span + @as(u64, sq) - 1;
    return @intCast(@min(@as(u64, sk), vis));
}

/// Exact Stock MLX 0.33.0 2-pass block count (`scaled_dot_product_attention.cpp:840-867`).
/// Keys strictly on `arch_size` (`d.get_architecture().back()`: `'s'` Max, `'d'` Ultra, else default)
/// and `n_keys = visibleKeys(SK, SQ, window_size, csl)`.
pub fn stockSdpa2PassBlocks(arch_size: u8, n_simds: u32, n_keys: u32) u32 {
    if (arch_size == 's') {
        if (n_keys > 1024 and n_simds > 4) {
            if (n_keys <= 8192) return 128;
            if (n_keys <= 32768) return 256;
            if (n_keys <= 65536) return 512;
            return 1024;
        }
        return 64;
    } else if (arch_size == 'd') {
        if (n_simds <= 2 and n_keys > 8192) return 256;
        if (n_simds >= 6) {
            if (n_keys >= 16384 and n_keys < 65536) return 512;
            if (n_keys >= 65536) return 1024;
        }
        return 128;
    } else {
        return if (n_simds >= 4) 64 else 32;
    }
}

/// Exact Stock MLX 0.33.0 `use_nax_split` (`scaled_dot_product_attention.cpp:38-41`).
pub fn stockUseNaxSplit(call: StockSdpaCall) bool {
    return call.supports_nax and (call.D % 32 == 0) and (call.enable_tf32 or call.dtype != .float32);
}

fn supportsFullHeadDim(D: u32) bool {
    return D == 64 or D == 72 or D == 80 or D == 96 or D == 128 or D == 192 or D == 256;
}

fn supportsVectorHeadDim(D: u32) bool {
    return D == 64 or D == 96 or D == 128 or D == 192 or D == 256;
}

/// Exact Stock MLX 0.33.0 `use_split` (`scaled_dot_product_attention.cpp:44-63`).
pub fn stockUseSplit(call: StockSdpaCall) bool {
    if (call.HKV == 0 or (call.HQ % call.HKV) != 0) return false;
    if (!supportsFullHeadDim(call.D)) return false;
    if (call.SQ == 0 or call.SQ > 8) return false;
    const gqa: u64 = call.HQ / call.HKV;
    const rows: u64 = @as(u64, call.SQ) * gqa;
    if (rows <= 32 or rows > 128) return false;
    if (!(stockUseNaxSplit(call) or call.HKV > 1)) return false;
    if (call.SK < 128) return false;
    if (call.has_arr_mask or call.has_sinks or call.window_size > 0) return false;
    return true;
}

/// Exact Stock MLX 0.33.0 `has_fused_kernel` (`scaled_dot_product_attention.cpp:1185-1315`, `D_q == D_v <= 256`).
pub fn stockHasFusedKernel(call: StockSdpaCall) bool {
    if (call.B == 0 or call.HQ == 0 or call.HKV == 0 or call.SQ == 0 or call.SK == 0) return false;
    if ((call.HQ % call.HKV) != 0) return false;
    if (call.dtype != .float16 and call.dtype != .bfloat16 and call.dtype != .float32) return false;
    const has_mask = call.is_causal or call.has_arr_mask;
    if (call.SQ > 8) {
        if (!supportsFullHeadDim(call.D)) return false;
        if (has_mask and !call.has_arr_mask and !(call.SQ <= call.SK and call.is_causal)) return false;
        return true;
    } else {
        if (!supportsVectorHeadDim(call.D)) return false;
        if (call.SQ > call.SK) return false;
        const gqa: u64 = call.HQ / call.HKV;
        const rows: u64 = @as(u64, call.SQ) * gqa;
        if (!stockUseSplit(call) and rows > 32) return false;
        return true;
    }
}

/// Exact Stock MLX 0.33.0 `ScaledDotProductAttention::use_fallback` (`scaled_dot_product_attention.cpp:1680-1778`).
pub fn stockUseFallback(call: StockSdpaCall) bool {
    const has_fused = stockHasFusedKernel(call);
    if (call.force_fused) return false;
    if (!has_fused) return true;

    const nax_dtype_ok = call.supports_nax and (call.enable_tf32 or call.dtype != .float32);
    const bh: u64 = @as(u64, call.B) * @as(u64, call.HQ);

    if (nax_dtype_ok and call.D == 256 and (call.is_causal or call.has_arr_mask)) {
        if (call.SQ >= 1024) return false;
        if ((call.dtype == .float16 or call.dtype == .bfloat16) and call.SQ >= 512 and bh >= 8) {
            return false;
        }
    }

    if (!call.supports_nax and (call.dtype == .float16 or call.dtype == .bfloat16) and
        call.is_causal and call.D == 256 and call.SQ >= 2048 and call.SQ == call.SK)
    {
        return false;
    }

    if (call.SQ > 8) {
        return call.D == 192 or call.D == 256;
    }
    const gqa: u64 = call.HQ / call.HKV;
    const rows: u64 = @as(u64, call.SQ) * gqa;
    if (rows > 32 and rows <= 128) return false;
    return call.D == 192;
}

/// Complete Layer-1 Stock MLX 0.33.0 SDPA route choice (`scaled_dot_product_attention.cpp`).
pub fn chooseStockSdpa(call: StockSdpaCall) StockSdpaChoice {
    const has_fused = stockHasFusedKernel(call);
    if (call.force_fused and !has_fused) return .refuse_force_fused;
    if (stockUseFallback(call)) return .unfused;

    const gqa: u32 = call.HQ / call.HKV;

    // 1. Split attention (`SQ <= 8`, `32 < SQ * gqa <= 128`, unmasked/no-sinks/no-window, `SK >= 128`).
    if (stockUseSplit(call)) {
        const nax = stockUseNaxSplit(call);
        var bq: u32 = if (nax) 16 else 32;
        var bk: u32 = 32;
        var wm: u32 = if (nax) 1 else 4;
        var wn: u32 = if (nax) (if (call.D == 256) 2 else 1) else (if (call.D >= 128) 2 else 1);
        var target_tgs: u32 = if (nax) 320 else 160;

        if (!nax and call.D == 256) {
            const before_m3 = call.arch_gen != 0 and call.arch_gen < 15;
            const ultra = call.arch_size == 'd';
            if (call.dtype == .float32) {
                bk = 16;
            } else if (@as(u64, gqa) * @as(u64, call.SQ) <= 48 and call.SK >= 8192) {
                bq = 48;
                wm = 6;
                wn = if (before_m3 and call.dtype == .bfloat16) 2 else 1;
                target_tgs = if (before_m3 and ultra) 320 else 160;
            } else if (call.SK >= 1024 and !(before_m3 and ultra)) {
                bk = 16;
            }
        }
        if (call.arch_size == 'g' or call.arch_size == 'p') {
            target_tgs /= 2;
        }

        const row_groups: u32 = ceilDiv(gqa * call.SQ, bq);
        const nk: u32 = ceilDiv(call.SK, bk);
        const current_tgs: u32 = @max(@as(u32, 1), call.B * call.HKV * row_groups);
        const blocks0: u32 = @max(@as(u32, 1), target_tgs / current_tgs);
        const split_blocks: u32 = ceilDiv(nk, blocks0);
        const blocks: u32 = ceilDiv(nk, split_blocks);

        if (nax) {
            return .{ .split_nax = .{
                .blocks = blocks,
                .split_blocks = split_blocks,
                .row_groups = row_groups,
                .bk = bk,
                .wn = wn,
            } };
        }
        return .{ .split_steel = .{
            .blocks = blocks,
            .split_blocks = split_blocks,
            .row_groups = row_groups,
            .bq = bq,
            .bk = bk,
            .wm = wm,
            .wn = wn,
        } };
    }

    // 2. Vector attention (`SQ <= 8`, `SQ * gqa <= 32`, `SQ <= SK`).
    if (call.SQ <= 8) {
        const csl = call.is_causal and call.SQ > 1;
        const n_keys = visibleKeys(call.SK, call.SQ, call.window_size, csl);
        const n_simds: u32 = gqa * call.SQ;
        const blocks = stockSdpa2PassBlocks(call.arch_size, n_simds, n_keys);
        const use_2pass = (((call.arch_size == 'd' or call.arch_size == 's') and n_keys >= 1024) or
            (call.HKV < call.HQ and n_keys >= 4096));
        if (use_2pass) {
            const gqa_dims = (gqa == 8 and (call.D == 64 or call.D == 128)) or
                ((gqa == 12 or gqa == 16) and call.D == 128);
            const use_gqa_p1 = !call.has_arr_mask and !call.has_sinks and call.window_size <= 0 and
                call.SQ == 1 and call.SK >= 8192 and gqa_dims;
            return .{ .vector_2pass = .{
                .csl = csl,
                .blocks = blocks,
                .use_gqa_p1 = use_gqa_p1,
            } };
        }
        return .{ .vector_1pass = .{
            .csl = csl,
            .fallback_2pass_blocks = blocks,
        } };
    }

    // 3. Full attention (`SQ > 8`).
    // `scaled_dot_product_attention.cpp:450-452`: NAX for D in {64, 96, 128, 256} when `enable_tf32 || dtype != f32`.
    if (call.supports_nax and
        (call.D == 64 or call.D == 96 or call.D == 128 or call.D == 256) and
        (call.enable_tf32 or call.dtype != .float32))
    {
        const dsplit = (call.D == 256);
        return .{ .full_nax = .{
            .bq = 64,
            .bk = 32,
            .wm = 4,
            .wn = if (dsplit) 2 else 1,
            .dsplit = dsplit,
        } };
    }

    // Non-NAX Steel full attention (`scaled_dot_product_attention.cpp:547-556`).
    const bk: u32 = if (call.D == 256 and call.dtype != .float32 and call.arch_size == 'd')
        32
    else if (call.D < 128)
        32
    else
        16;
    return .{ .full_steel = .{
        .bq = 32,
        .bk = bk,
        .wm = 4,
        .wn = if (call.D == 256) 2 else 1,
    } };
}

// ══════════════════════════════════════════════════════════════════════════════
// Layer 2: Quicksilver Metal Unit Mapping, op_contract Validation & Dispatch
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

/// Exact binary layout of Stock MLX `mlx::steel::AttnParams` (`steel/attn/params.h`).
const SteelAttnParams = extern struct {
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

const F16_F32_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .float16, .float32 });
const MASK_F16_F32_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bool_, .float16, .float32 });

fn vectorUnitId(dt: types.DType) Error!metal_units.UnitId {
    return switch (dt) {
        .float16 => .kg_ops_sdpa_vector_f16,
        .float32 => .kg_ops_sdpa_vector_f32,
        else => Error.UnsupportedDType,
    };
}

fn steelUnitId(dt: types.DType, is_nax: bool) Error!metal_units.UnitId {
    return switch (dt) {
        .float16 => if (is_nax) .kg_ops_steel_attn_nax_f16 else .kg_ops_steel_attn_f16,
        .float32 => if (is_nax) .kg_ops_steel_attn_nax_f32 else .kg_ops_steel_attn_f32,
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
    const mm = types.resolvePrimaryMode(caller, .mlx_safe);
    return cache.getOrCompileStaticFc(dev, .msl, metal_units.get(unit_id).source, fn_name_z, mm, fc);
}

fn vector1PassName(dt: types.DType, D: u32) Error![:0]const u8 {
    return switch (dt) {
        .float16 => switch (D) {
            64 => "sdpa_vector_float16_t_64_64",
            96 => "sdpa_vector_float16_t_96_96",
            128 => "sdpa_vector_float16_t_128_128",
            192 => "sdpa_vector_float16_t_192_192",
            256 => "sdpa_vector_float16_t_256_256",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => "sdpa_vector_float_64_64",
            96 => "sdpa_vector_float_96_96",
            128 => "sdpa_vector_float_128_128",
            192 => "sdpa_vector_float_192_192",
            256 => "sdpa_vector_float_256_256",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

fn vector2Pass1Name(dt: types.DType, D: u32) Error![:0]const u8 {
    return switch (dt) {
        .float16 => switch (D) {
            64 => "sdpa_vector_2pass_1_float16_t_64_64",
            96 => "sdpa_vector_2pass_1_float16_t_96_96",
            128 => "sdpa_vector_2pass_1_float16_t_128_128",
            192 => "sdpa_vector_2pass_1_float16_t_192_192",
            256 => "sdpa_vector_2pass_1_float16_t_256_256",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => "sdpa_vector_2pass_1_float_64_64",
            96 => "sdpa_vector_2pass_1_float_96_96",
            128 => "sdpa_vector_2pass_1_float_128_128",
            192 => "sdpa_vector_2pass_1_float_192_192",
            256 => "sdpa_vector_2pass_1_float_256_256",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

fn vector2Pass1Tk1Name(dt: types.DType, D: u32) ?[:0]const u8 {
    return switch (dt) {
        .float16 => if (D == 256) "sdpa_vector_2pass_1_float16_t_256_256_tk1" else null,
        .float32 => switch (D) {
            192 => "sdpa_vector_2pass_1_float_192_192_tk1",
            256 => "sdpa_vector_2pass_1_float_256_256_tk1",
            else => null,
        },
        else => null,
    };
}

fn vector2Pass1GqaName(dt: types.DType, gqa: u32, D: u32) ?[:0]const u8 {
    return switch (dt) {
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

fn vector2Pass2Name(dt: types.DType, D: u32) Error![:0]const u8 {
    return switch (dt) {
        .float16 => switch (D) {
            64 => "sdpa_vector_2pass_2_float16_t_64",
            96 => "sdpa_vector_2pass_2_float16_t_96",
            128 => "sdpa_vector_2pass_2_float16_t_128",
            192 => "sdpa_vector_2pass_2_float16_t_192",
            256 => "sdpa_vector_2pass_2_float16_t_256",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => "sdpa_vector_2pass_2_float_64",
            96 => "sdpa_vector_2pass_2_float_96",
            128 => "sdpa_vector_2pass_2_float_128",
            192 => "sdpa_vector_2pass_2_float_192",
            256 => "sdpa_vector_2pass_2_float_256",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

fn splitReduceName(dt: types.DType, D: u32) Error![:0]const u8 {
    return switch (dt) {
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

fn fullNaxName(dt: types.DType, D: u32, bool_mask: bool) Error![:0]const u8 {
    return switch (dt) {
        .float16 => switch (D) {
            64 => if (bool_mask) "steel_attention_float16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_" else "steel_attention_float16_bq64_bk32_bd64_bv64_wm4_wn1_maskfloat16",
            96 => if (bool_mask) "steel_attention_float16_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_" else "steel_attention_float16_bq64_bk32_bd96_bv96_wm4_wn1_maskfloat16",
            128 => if (bool_mask) "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_" else "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat16",
            256 => if (bool_mask) "steel_attention_dsplit_float16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_dsplit_float16_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat16",
            else => Error.UnsupportedOperation,
        },
        .float32 => switch (D) {
            64 => if (bool_mask) "steel_attention_float32_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_" else "steel_attention_float32_bq64_bk32_bd64_bv64_wm4_wn1_maskfloat32",
            96 => if (bool_mask) "steel_attention_float32_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_" else "steel_attention_float32_bq64_bk32_bd96_bv96_wm4_wn1_maskfloat32",
            128 => if (bool_mask) "steel_attention_float32_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_" else "steel_attention_float32_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat32",
            256 => if (bool_mask) "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_" else "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat32",
            else => Error.UnsupportedOperation,
        },
        else => Error.UnsupportedDType,
    };
}

fn fullSteelName(dt: types.DType, bk: u32, D: u32, bool_mask: bool) Error![:0]const u8 {
    return switch (dt) {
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

fn vec1PDims(
    facts: *const op_contract.Facts(StockVec1PArg),
    _: void,
) op_contract.Error!op_contract.Need(StockVec1PArg, op_contract.SdpaDims) {
    const d = try validateBaseSdpa4D(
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
            .v = d.k_elems,
            .mask = if (facts.get(.mask) != null) 1 else 0,
            .sinks = if (facts.get(.sinks) != null) d.HQ else 0,
            .o = d.q_elems,
        }),
    };
}

pub const sdpa_stock_vec1p_contract: op_contract.OpContract(
    StockVec1PArg,
    StockVec1PRoute,
    void,
    op_contract.SdpaDims,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec1PArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec1PArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .mask = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.any, .dtypes = MASK_F16_F32_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec1PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .o = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec1PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            "sdpa_vector_float16_t_64_64",
            "sdpa_vector_float16_t_96_96",
            "sdpa_vector_float16_t_128_128",
            "sdpa_vector_float16_t_192_192",
            "sdpa_vector_float16_t_256_256",
            "sdpa_vector_float_64_64",
            "sdpa_vector_float_96_96",
            "sdpa_vector_float_128_128",
            "sdpa_vector_float_192_192",
            "sdpa_vector_float_256_256",
        },
    }),
    .dims = vec1PDims,
};

pub const StockVec2PArg = enum(u8) { q, k, v, mask, sinks, partial_o, sums, maxs, o };
pub const StockVec2PRoute = enum(u8) { metal = 0 };

fn vec2PDims(
    facts: *const op_contract.Facts(StockVec2PArg),
    blocks: u32,
) op_contract.Error!op_contract.Need(StockVec2PArg, op_contract.SdpaDims) {
    const d = try validateBaseSdpa4D(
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
    const need_po = try op_contract.checkedMulU64(need_sm, d.D);
    return .{
        .dims = d,
        .elems = .init(.{
            .q = d.q_elems,
            .k = d.k_elems,
            .v = d.k_elems,
            .mask = if (facts.get(.mask) != null) 1 else 0,
            .sinks = if (facts.get(.sinks) != null) d.HQ else 0,
            .partial_o = need_po,
            .sums = need_sm,
            .maxs = need_sm,
            .o = d.q_elems,
        }),
    };
}

pub const sdpa_stock_vec2p_contract: op_contract.OpContract(
    StockVec2PArg,
    StockVec2PRoute,
    u32,
    op_contract.SdpaDims,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec2PArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec2PArg.q), .layout = .init(.{ .metal = .inner_unit }), .extent = .exact, .in_place_with = null },
        .mask = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.any, .dtypes = MASK_F16_F32_DTYPES, .dtype_as = null, .layout = .init(.{ .metal = .strided }), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec2PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .partial_o = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec2PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .sums = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .maxs = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .o = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockVec2PArg.q), .layout = .init(.{ .metal = .row_contiguous }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal = &.{
            "sdpa_vector_2pass_1_float16_t_64_64",
            "sdpa_vector_2pass_1_float16_t_96_96",
            "sdpa_vector_2pass_1_float16_t_128_128",
            "sdpa_vector_2pass_1_float16_t_192_192",
            "sdpa_vector_2pass_1_float16_t_256_256",
            "sdpa_vector_2pass_1_float16_t_256_256_tk1",
            "sdpa_vector_2pass_1_gqa_8_float16_t_64_64",
            "sdpa_vector_2pass_1_gqa_8_float16_t_128_128",
            "sdpa_vector_2pass_1_gqa_12_float16_t_128_128",
            "sdpa_vector_2pass_1_gqa_16_float16_t_128_128",
            "sdpa_vector_2pass_2_float16_t_64",
            "sdpa_vector_2pass_2_float16_t_96",
            "sdpa_vector_2pass_2_float16_t_128",
            "sdpa_vector_2pass_2_float16_t_192",
            "sdpa_vector_2pass_2_float16_t_256",
            "sdpa_vector_2pass_1_float_64_64",
            "sdpa_vector_2pass_1_float_96_96",
            "sdpa_vector_2pass_1_float_128_128",
            "sdpa_vector_2pass_1_float_192_192",
            "sdpa_vector_2pass_1_float_256_256",
            "sdpa_vector_2pass_1_float_192_192_tk1",
            "sdpa_vector_2pass_1_float_256_256_tk1",
            "sdpa_vector_2pass_1_gqa_8_float_64_64",
            "sdpa_vector_2pass_1_gqa_8_float_128_128",
            "sdpa_vector_2pass_1_gqa_12_float_128_128",
            "sdpa_vector_2pass_1_gqa_16_float_128_128",
            "sdpa_vector_2pass_2_float_64",
            "sdpa_vector_2pass_2_float_96",
            "sdpa_vector_2pass_2_float_128",
            "sdpa_vector_2pass_2_float_192",
            "sdpa_vector_2pass_2_float_256",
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

const SPLIT_REDUCE_KERNELS = [_][:0]const u8{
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
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = null, .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockSplitArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockSplitArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .partials = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal_nax = .row_contiguous, .metal_steel = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .sums = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal_nax = .row_contiguous, .metal_steel = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .maxs = .{ .role = .buffer_rw, .required = true, .rank = op_contract.Rank.any, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = .init(.{ .metal_nax = .row_contiguous, .metal_steel = .row_contiguous }), .extent = .at_least, .in_place_with = null },
        .o = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockSplitArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal_nax = &(.{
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
        .metal_steel = &(.{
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
) op_contract.Error!op_contract.Need(StockFullArg, op_contract.SdpaDims) {
    const d = try validateBaseSdpa4D(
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
            .v = d.k_elems,
            .mask = if (facts.get(.mask) != null) 1 else 0,
            .sinks = if (facts.get(.sinks) != null) d.HQ else 0,
            .o = d.q_elems,
        }),
    };
}

pub const sdpa_stock_full_contract: op_contract.OpContract(
    StockFullArg,
    StockFullRoute,
    void,
    op_contract.SdpaDims,
) = .{
    .args = .init(.{
        .q = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = null, .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .k = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockFullArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockFullArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
        .mask = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.any, .dtypes = MASK_F16_F32_DTYPES, .dtype_as = null, .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = false, .rank = op_contract.Rank.exact(1), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockFullArg.q), .layout = .init(.{ .metal_nax = .row_contiguous, .metal_steel = .row_contiguous }), .extent = .exact, .in_place_with = null },
        .o = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = F16_F32_DTYPES, .dtype_as = @intFromEnum(StockFullArg.q), .layout = .init(.{ .metal_nax = .inner_unit, .metal_steel = .inner_unit }), .extent = .exact, .in_place_with = null },
    }),
    .kernels = .init(.{
        .metal_nax = &.{
            "steel_attention_float16_bq64_bk32_bd64_bv64_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_",
            "steel_attention_float16_bq64_bk32_bd96_bv96_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_",
            "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_",
            "steel_attention_dsplit_float16_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat16",
            "steel_attention_dsplit_float16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_",
            "steel_attention_float32_bq64_bk32_bd64_bv64_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_",
            "steel_attention_float32_bq64_bk32_bd96_bv96_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq64_bk32_bd96_bv96_wm4_wn1_maskbool_",
            "steel_attention_float32_bq64_bk32_bd128_bv128_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_",
            "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskfloat32",
            "steel_attention_dsplit_float32_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_",
        },
        .metal_steel = &.{
            "steel_attention_float16_bq32_bk32_bd64_bv64_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd64_bv64_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk32_bd72_bv72_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd72_bv72_wm4_wn1_maskbool_",
            "steel_attention_float16_bq32_bk32_bd80_bv80_wm4_wn1_maskfloat16",
            "steel_attention_float16_bq32_bk32_bd80_bv80_wm4_wn1_maskbool_",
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
            "steel_attention_float32_bq32_bk32_bd96_bv96_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk32_bd96_bv96_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk16_bd128_bv128_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk16_bd128_bv128_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk16_bd192_bv192_wm4_wn1_maskfloat32",
            "steel_attention_float32_bq32_bk16_bd192_bv192_wm4_wn1_maskbool_",
            "steel_attention_float32_bq32_bk16_bd256_bv256_wm4_wn2_maskfloat32",
            "steel_attention_float32_bq32_bk16_bd256_bv256_wm4_wn2_maskbool_",
        },
    }),
    .dims = fullDims,
};

fn buildVectorFc(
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

/// Checks Stock MLX `scaled_dot_product_attention.cpp:756`: whether the 1-pass `sdpa_vector`
/// pipeline supports 1024 threads/threadgroup on this GPU. Result is cached in `PipelineCache`.
pub fn vector1PassFits(
    dev: Device,
    cache: *PipelineCache,
    dt: types.DType,
    D: u32,
    csl: bool,
    has_mask: bool,
    bool_mask: bool,
    has_sinks: bool,
    window_size: i32,
    caller: MathCaller,
) Error!bool {
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    const unit_id = try vectorUnitId(dt);
    const fn_name = try vector1PassName(dt, D);
    const fc = buildVectorFc(has_mask, bool_mask, csl, has_sinks, null, window_size);
    const pso = try getUnitPso(dev, cache, unit_id, fn_name, caller, &fc);
    return pso.maxTotalThreadsPerThreadgroup() >= 1024;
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
    const has_sinks = (sinks_opt != null);

    const unit_id = try vectorUnitId(q.dtype);
    const fn_name = try vector1PassName(q.dtype, d.D);
    const fc = buildVectorFc(has_mask, bool_mask, csl, has_sinks, null, window_size);
    const pso = try getUnitPso(dev, cache, unit_id, fn_name, caller, &fc);
    const tg_threads = try ops.mlxRequiredThreadgroupThreads(pso, 1024);

    const gqa_i32: i32 = @intCast(d.HQ / d.HKV);
    const sk_i32: i32 = std.math.cast(i32, d.SK) orelse return Error.InvalidShape;
    const hq_i32: i32 = std.math.cast(i32, d.HQ) orelse return Error.InvalidShape;
    const k_hs: u64 = @intCast(if (d.HKV == 1) k.strides[0] else k.strides[1]);
    const k_ss: u64 = @intCast(k.strides[2]);
    const v_hs: u64 = @intCast(if (d.HKV == 1) v.strides[0] else v.strides[1]);
    const v_ss: u64 = @intCast(v.strides[2]);
    const bh: u32 = std.math.mul(u32, d.B, d.HQ) catch return Error.InvalidShape;

    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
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
    const p2_name = try vector2Pass2Name(q.dtype, d.D);
    const pso2 = try getUnitPso(dev, cache, unit_id, p2_name, caller, &.none);
    const p2_tg = try ops.mlxRequiredThreadgroupThreads(pso2, 1024);

    const ticket = val.ticket();

    if (use_gqa_p1 and !has_mask and !has_sinks and window_size <= 0 and d.SQ == 1) {
        if (vector2Pass1GqaName(q.dtype, gqa, d.D)) |gqa_name| {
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
    const p1_name = try vector2Pass1Name(q.dtype, d.D);
    var pso1 = try getUnitPso(dev, cache, unit_id, p1_name, caller, &fc);
    if (req_threads > pso1.maxTotalThreadsPerThreadgroup()) {
        if (vector2Pass1Tk1Name(q.dtype, d.D)) |tk1_name| {
            pso1 = try getUnitPso(dev, cache, unit_id, tk1_name, caller, &fc);
        }
    }
    _ = try ops.mlxRequiredThreadgroupThreads(pso1, req_threads);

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
    try enc.bindPipeline(ticket, pso1);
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
    if (dev.vt.kind != .metal) return Error.UnsupportedOperation;
    if (is_nax and !dev.info.supportsNax()) return Error.UnsupportedOperation;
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
    if (d.B == 0 or d.HQ == 0 or d.SQ == 0 or d.SK == 0) return;

    const has_mask = (mask_opt != null);
    const bool_mask = if (mask_opt) |m| (m.dtype == .bool_) else false;
    if (has_mask and !bool_mask and mask_opt.?.dtype != q.dtype) return Error.InvalidDType;
    const has_sinks = (sinks_opt != null);

    const nq: u32 = ceilDiv(d.SQ, bq);
    const nk: u32 = ceilDiv(d.SK, bk);
    const nq_aligned: u32 = d.SQ / bq;
    const nk_aligned: u32 = d.SK / bk;
    const ql_rem: u32 = d.SQ - nq_aligned * bq;
    const kl_rem: u32 = d.SK - nk_aligned * bk;
    const sk_i32 = std.math.cast(i32, d.SK) orelse return Error.InvalidShape;
    const sq_i32 = std.math.cast(i32, d.SQ) orelse return Error.InvalidShape;

    const params: SteelAttnParams = .{
        .B = std.math.cast(i32, d.B) orelse return Error.InvalidShape,
        .H = std.math.cast(i32, d.HQ) orelse return Error.InvalidShape,
        .D = @intCast(d.D),
        .qL = sq_i32,
        .kL = sk_i32,
        .gqa_factor = @intCast(d.HQ / d.HKV),
        .scale = scale,
        .NQ = @intCast(nq),
        .NK = @intCast(nk),
        .NQ_aligned = @intCast(nq_aligned),
        .NK_aligned = @intCast(nk_aligned),
        .qL_rem = @intCast(ql_rem),
        .kL_rem = @intCast(kl_rem),
        .qL_off = sk_i32 - sq_i32,
        .Q_strides = .{ q.strides[0], q.strides[1], q.strides[2] },
        .K_strides = .{ k.strides[0], k.strides[1], k.strides[2] },
        .V_strides = .{ v.strides[0], v.strides[1], v.strides[2] },
        .O_strides = .{ o.strides[0], o.strides[1], o.strides[2] },
    };

    var fc: device.FnConstants = .{};
    fc.putBool(200, ql_rem == 0) catch unreachable;
    fc.putBool(201, kl_rem == 0) catch unreachable;
    fc.putBool(300, has_mask) catch unreachable;
    fc.putBool(301, is_causal) catch unreachable;
    fc.putBool(302, has_sinks) catch unreachable;
    fc.putBool(303, false) catch unreachable; // save_lse
    fc.putInt32(304, window_size) catch unreachable;

    const unit_id = try steelUnitId(q.dtype, is_nax);
    const fn_name = if (is_nax)
        try fullNaxName(q.dtype, d.D, bool_mask)
    else
        try fullSteelName(q.dtype, bk, d.D, bool_mask);
    const pso = try getUnitPso(dev, cache, unit_id, fn_name, caller, &fc);

    const ticket = val.ticket();
    try enc.bindPipeline(ticket, pso);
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
