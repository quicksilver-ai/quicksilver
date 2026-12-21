// SPDX-License-Identifier: Apache-2.0
//! Single authoritative comptime table of static Metal kernel units and compile options.
//!
//! Both the host AOT precompiler (`scripts/qs_aot.zig`) and the runtime (`quicksilver`)
//! read this exact table so unit membership, exact source bytes, math modes, Metal std,
//! and compiler macros cannot drift apart.

const std = @import("std");
const kg_elem = @import("quickgroup_elem");
const kg_llm = @import("quickgroup_llm");
const kg_ops = @import("quickgroup_ops");
const kg_nax = @import("quickgroup_nax");
const kg_formats_msl = @import("quickgroup_formats_msl");
const kg_common_smoke_msl = @import("quickgroup_common_smoke_msl");
const kg_attn_msl = @import("quickgroup_attn_msl");

/// Metal language standard declared per unit.
pub const MetalStd = enum {
    metal3_2,
    metal4_0,

    pub fn stdFlag(self: MetalStd) []const u8 {
        return switch (self) {
            .metal3_2 => "-std=metal3.2",
            .metal4_0 => "-std=metal4.0",
        };
    }

    pub fn minOsFlag(self: MetalStd) []const u8 {
        return switch (self) {
            .metal3_2 => "-mmacosx-version-min=15.0",
            .metal4_0 => "-mmacosx-version-min=26.0",
        };
    }

    /// `MTLLanguageVersion` tag registered in the precompiled library table.
    /// `0` means language-version agnostic (Metal 3.2 AIR loads on all supported macOS runtimes).
    pub fn langVer(self: MetalStd) u32 {
        return switch (self) {
            .metal3_2 => 0,
            .metal4_0 => 0x00040000,
        };
    }
};

/// Integer encoding shared with `src/c/qs_metal.h` (`QS_MATH_*`) and `src/types.zig` (`MathMode`).
pub const MathMode = enum(c_int) {
    fast = 0,
    precise = 1,
    relaxed = 2,
    mlx_safe = 3,

    pub fn name(self: MathMode) []const u8 {
        return @tagName(self);
    }
};

pub const AotPolicy = enum {
    precompiled,
    jit_only,
};

pub const JitMathMode = enum(u32) {
    fast = 0,
    safe = 1,
    relaxed = 2,
};

pub const MACRO_REQUIRE_PRECISE: u32 = 1 << 0;
pub const MACRO_FP_CONTRACT_ON: u32 = 1 << 1;
pub const MACRO_FAST_MATH: u32 = 1 << 2;

/// Single authoritative owner of Metal AOT and JIT compile options (math mode +
/// preprocessor macros + declared std). Both `scripts/qs_aot.zig` (AOT) and
/// `src/backend/metal.zig` -> `src/c/qs_metal.m` (JIT) consume this function directly.
pub const CompileOptions = struct {
    std_flag: []const u8,
    min_os_flag: []const u8,
    metal_math_mode_flag: []const u8,
    legacy_math_mode_flag: []const u8,
    fallback_fast_math_flag: []const u8,
    macros: []const []const u8,
    jit_math_mode: JitMathMode,
    macro_mask: u32,
    lang_ver: u32,
};

pub fn compileOptions(mode: MathMode, metal_std: MetalStd) CompileOptions {
    return switch (mode) {
        .precise => .{
            .std_flag = metal_std.stdFlag(),
            .min_os_flag = metal_std.minOsFlag(),
            .metal_math_mode_flag = "-fmetal-math-mode=safe",
            .legacy_math_mode_flag = "-fmath-mode=safe",
            .fallback_fast_math_flag = "-fno-fast-math",
            .macros = &.{"-DQS_REQUIRE_PRECISE=1"},
            .jit_math_mode = .safe,
            .macro_mask = MACRO_REQUIRE_PRECISE,
            .lang_ver = metal_std.langVer(),
        },
        .mlx_safe => .{
            .std_flag = metal_std.stdFlag(),
            .min_os_flag = metal_std.minOsFlag(),
            .metal_math_mode_flag = "-fmetal-math-mode=safe",
            .legacy_math_mode_flag = "-fmath-mode=safe",
            .fallback_fast_math_flag = "-fno-fast-math",
            .macros = &.{ "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1" },
            .jit_math_mode = .safe,
            .macro_mask = MACRO_REQUIRE_PRECISE | MACRO_FP_CONTRACT_ON,
            .lang_ver = metal_std.langVer(),
        },
        .fast => .{
            .std_flag = metal_std.stdFlag(),
            .min_os_flag = metal_std.minOsFlag(),
            .metal_math_mode_flag = "-fmetal-math-mode=fast",
            .legacy_math_mode_flag = "-fmath-mode=fast",
            .fallback_fast_math_flag = "-ffast-math",
            .macros = &.{"-DQS_FAST_MATH=1"},
            .jit_math_mode = .fast,
            .macro_mask = MACRO_FAST_MATH,
            .lang_ver = metal_std.langVer(),
        },
        .relaxed => .{
            .std_flag = metal_std.stdFlag(),
            .min_os_flag = metal_std.minOsFlag(),
            .metal_math_mode_flag = "-fmetal-math-mode=relaxed",
            .legacy_math_mode_flag = "-fmath-mode=relaxed",
            .fallback_fast_math_flag = "-fno-fast-math",
            .macros = &.{},
            .jit_math_mode = .relaxed,
            .macro_mask = 0,
            .lang_ver = metal_std.langVer(),
        },
    };
}

pub const UnitId = enum {
    qs_nax_ops,
    qs_mlx_nax_qmm,
    qs_mlx_nax_sdpa,
    qs_mlx_nax_gemm_thin,
    qs_mlx_nax_gemm_splitk,
    qs_mlx_nax_gemm_fused,
    qs_mlx_nax_splitk_accum,
    kg_elem_unary_binary,
    kg_elem_movement,
    kg_elem_reduce_tile,
    kg_elem_index_sort_quant,
    kg_elem_nn_sdpa,
    kg_ops_copy,
    kg_ops_layout,
    kg_ops_norm_reduce,
    kg_ops_matmul_mlx,
    kg_ops_matmul,
    kg_ops_sdpa,
    kg_llm_core,
    kg_llm_transcendental,
    kg_formats_decode,
    kg_common_smoke,
    kg_attn_merge,
    kg_attn_dense_nax_bf16,
    kg_attn_lane_bf16,
    kg_attn_qkv_packed_bf16,
};

pub const Unit = struct {
    id: UnitId,
    name: []const u8,
    source: []const u8,
    modes: []const MathMode,
    metal_std: MetalStd,
    aot: AotPolicy = .precompiled,
    jit_reason: ?[]const u8 = null,
};

/// Single-owner mapping from `quickgroup_llm.UnitMathMode` to `MathMode`.
/// `mlx_safe` is Metal-only (`MTLMathModeSafe` + `QS_FP_CONTRACT_ON=1`); non-Metal backends
/// resolve `.mlx_safe` to `.precise`.
pub fn llmUnitMathMode(is_metal: bool, declared: kg_llm.UnitMathMode) MathMode {
    return switch (declared) {
        .precise => .precise,
        .mlx_safe => if (is_metal) .mlx_safe else .precise,
    };
}

/// Single-owner tile geometry for NAX BF16 split-K and fused GEMM specializations
/// (shared with `src/mlx_nax_gemm.zig` so AOT unit instantiation and runtime dispatch cannot drift).
pub const NaxGemmTile = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

pub const nax_splitk_tiles = [_]NaxGemmTile{
    .{ .bm = 64, .bn = 64, .bk = 256, .wm = 2, .wn = 2 },
    .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2 },
    .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4 },
    .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4 },
};

pub const nax_fused_tiles = [_]NaxGemmTile{
    .{ .bm = 128, .bn = 128, .bk = 512, .wm = 4, .wn = 4 },
    .{ .bm = 128, .bn = 64, .bk = 512, .wm = 4, .wn = 2 },
    .{ .bm = 64, .bn = 128, .bk = 512, .wm = 2, .wn = 4 },
    .{ .bm = 64, .bn = 128, .bk = 256, .wm = 2, .wn = 4 },
    .{ .bm = 64, .bn = 128, .bk = 64, .wm = 2, .wn = 4 },
};

/// Single-owner comptime kernel symbol name for collapsed NAX split-K and fused GEMM entries.
pub fn naxGemmFnName(
    comptime prefix: []const u8,
    comptime t: NaxGemmTile,
    comptime tb: bool,
    comptime am: bool,
    comptime an: bool,
) [:0]const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        return std.fmt.comptimePrint("{s}{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_{s}_{s}_bf16", .{
            prefix,
            if (tb) "nt" else "nn",
            t.bm,
            t.bn,
            t.bk,
            t.wm,
            t.wn,
            if (am) "am1" else "am0",
            if (an) "an1" else "an0",
        });
    }
}

fn buildCollapsedNaxUnit(
    comptime body: []const u8,
    comptime prefix: []const u8,
    comptime impl_fn: []const u8,
    comptime tiles: []const NaxGemmTile,
) []const u8 {
    comptime {
        @setEvalBranchQuota(1_000_000);
        var out: []const u8 = kg_nax.GEMM_COMMON_MSL ++ "\n" ++ body ++ "\n";
        for (tiles) |t| {
            const args = std.fmt.comptimePrint("{d}, {d}, {d}, {d}, {d}", .{ t.bm, t.bn, t.bk, t.wm, t.wn });
            for ([_]bool{ false, true }) |tb| {
                for ([_]bool{ false, true }) |am| {
                    for ([_]bool{ false, true }) |an| {
                        const fn_name = naxGemmFnName(prefix, t, tb, am, an);
                        out = out ++ "QS_INSTANTIATE_KERNEL(\"" ++ fn_name ++ "\", " ++ impl_fn ++ ", bfloat, " ++ args ++ ", false, " ++
                            (if (tb) "true" else "false") ++ ", " ++
                            (if (am) "true" else "false") ++ ", " ++
                            (if (an) "true" else "false") ++ ", float)\n";
                    }
                }
            }
        }
        return out;
    }
}

const nax_gemm_splitk_all_msl = buildCollapsedNaxUnit(
    kg_nax.GEMM_SPLITK_MSL,
    "qs_mlx_gemm_splitk_nax_",
    "qs_mlx_gemm_splitk_nax_impl",
    &nax_splitk_tiles,
);

const nax_gemm_fused_all_msl = buildCollapsedNaxUnit(
    kg_nax.GEMM_FUSED_MSL,
    "qs_mlx_gemm_fused_nax_",
    "qs_mlx_gemm_fused_nax_impl",
    &nax_fused_tiles,
);

const nax_splitk_accum_msl: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct QsMlxSplitKAccumParams {
    \\  int k_partitions;
    \\  int partition_stride;
    \\  int ldd;
    \\  int M;
    \\};
    \\
    \\kernel void qs_mlx_gemm_splitk_accum_bf16_f32(
    \\    const device float* C_split [[buffer(0)]],
    \\    device bfloat* D [[buffer(1)]],
    \\    const constant QsMlxSplitKAccumParams& p [[buffer(2)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\  if (int(gid.x) >= p.ldd || int(gid.y) >= p.M) {
    \\    return;
    \\  }
    \\  const size_t base = size_t(gid.x) + size_t(gid.y) * size_t(p.ldd);
    \\  D += base;
    \\  C_split += base;
    \\
    \\  size_t offset = 0;
    \\  float out = 0.0f;
    \\  for (int i = 0; i < p.k_partitions; i++) {
    \\    out += C_split[offset];
    \\    offset += size_t(p.partition_stride);
    \\  }
    \\  D[0] = static_cast<bfloat>(out);
    \\}
    \\
;

/// Single authoritative table of all static Metal compilation units.
/// Slice 3 (Tier 2) collapses all 32 NAX split-K and 40 NAX fused specializations into
/// 2 precompiled units plus `qs_mlx_nax_splitk_accum` (34 entries total across 26 units),
/// eliminating mid-stream NAX JIT compile stalls when precompilation is enabled.
pub const units = [_]Unit{
    .{
        .id = .qs_nax_ops,
        .name = "qs_nax_ops.metal",
        .source = kg_nax.NAX_OPS_MSL,
        .modes = &.{ .precise, .fast },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_qmm,
        .name = "qs_mlx_nax_qmm.metal",
        .source = kg_nax.QMM_MSL,
        .modes = &.{ .precise, .fast },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_sdpa,
        .name = "qs_mlx_nax_sdpa.metal",
        .source = kg_nax.SDPA_MSL,
        .modes = &.{ .precise, .fast },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_gemm_thin,
        .name = "qs_mlx_nax_gemm_thin.metal",
        .source = kg_nax.GEMM_THIN_MSL,
        .modes = &.{ .precise, .fast },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_gemm_splitk,
        .name = "qs_mlx_nax_gemm_splitk.metal",
        .source = nax_gemm_splitk_all_msl,
        .modes = &.{ .precise, .fast },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_gemm_fused,
        .name = "qs_mlx_nax_gemm_fused.metal",
        .source = nax_gemm_fused_all_msl,
        .modes = &.{ .precise, .fast },
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_splitk_accum,
        .name = "qs_mlx_nax_splitk_accum.metal",
        .source = nax_splitk_accum_msl,
        .modes = &.{ .precise, .fast },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_unary_binary,
        .name = "qs_elem_unary_binary.qk.hpp",
        .source = kg_elem.UNARY_BINARY_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_movement,
        .name = "qs_elem_movement.qk.hpp",
        .source = kg_elem.MOVEMENT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_reduce_tile,
        .name = "qs_elem_reduce_tile.qk.hpp",
        .source = kg_elem.REDUCE_TILE_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_index_sort_quant,
        .name = "qs_elem_index_sort_quant.qk.hpp",
        .source = kg_elem.INDEX_SORT_QUANT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_elem_nn_sdpa,
        .name = "qs_elem_nn_sdpa.qk.hpp",
        .source = kg_elem.NN_SDPA_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_copy,
        .name = "qs_ops_copy.qk.hpp",
        .source = kg_ops.COPY_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_layout,
        .name = "qs_ops_layout.qk.hpp",
        .source = kg_ops.LAYOUT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_norm_reduce,
        .name = "qs_ops_norm_reduce.qk.hpp",
        .source = kg_ops.NORM_REDUCE_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_matmul_mlx,
        .name = "qs_ops_matmul_mlx.qk.hpp",
        .source = kg_ops.MATMUL_MLX_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_matmul,
        .name = "qs_ops_matmul.qk.hpp",
        .source = kg_ops.MATMUL_MSL,
        .modes = &.{ .precise, .fast },
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_ops_sdpa,
        .name = "qs_ops_sdpa.qk.hpp",
        .source = kg_ops.SDPA_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_llm_core,
        .name = "qs_llm_core.qk.hpp",
        .source = kg_llm.CORE_MSL,
        .modes = &.{llmUnitMathMode(true, kg_llm.CORE_MATH_MODE)},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_llm_transcendental,
        .name = "qs_llm_transcendental.qk.hpp",
        .source = kg_llm.TRANSCENDENTAL_MSL,
        .modes = &.{llmUnitMathMode(true, kg_llm.TRANSCENDENTAL_MATH_MODE)},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_formats_decode,
        .name = "qs_formats_decode.qk.hpp",
        .source = kg_formats_msl.FORMATS_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_common_smoke,
        .name = "qs_smoke_kernel.qk.hpp",
        .source = kg_common_smoke_msl.SMOKE_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_attn_merge,
        .name = "attn_merge.qk.hpp",
        .source = kg_attn_msl.MERGE_UNIT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal3_2,
    },
    .{
        .id = .kg_attn_dense_nax_bf16,
        .name = "attn_dense_nax_bf16.metal",
        .source = kg_attn_msl.DENSE_NAX_UNIT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_attn_lane_bf16,
        .name = "attn_lane_bf16.metal",
        .source = kg_attn_msl.LANE_UNIT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal4_0,
    },
    .{
        .id = .kg_attn_qkv_packed_bf16,
        .name = "attn_qkv_packed_bf16.metal",
        .source = kg_attn_msl.QKV_PACKED_UNIT_MSL,
        .modes = &.{.precise},
        .metal_std = .metal4_0,
    },
};

/// Single authoritative list of Metal/kernel source file suffixes owned by `metal_units`.
/// `zigcheck` rule `MU-1` imports this list directly so non-Metal `@embedFile` targets
/// (such as `.tsv`, `.cu`, `.md`) pass without allow rows and no second suffix list exists.
pub const METAL_SOURCE_SUFFIXES = [_][]const u8{
    ".metal",
    ".qk.hpp",
    ".qkh.hpp",
    ".h",
};

comptime {
    for (units) |u| {
        var matched = false;
        for (METAL_SOURCE_SUFFIXES) |suf| {
            if (std.mem.endsWith(u8, u.name, suf)) {
                matched = true;
                break;
            }
        }
        if (!matched) @compileError("metal_units: unit '" ++ u.name ++ "' suffix missing from METAL_SOURCE_SUFFIXES");
    }
}

pub fn get(id: UnitId) Unit {
    for (units) |u| {
        if (u.id == id) return u;
    }
    unreachable;
}

pub fn expectedPrecompiledEntryCount() usize {
    var total: usize = 0;
    for (units) |u| {
        if (u.aot == .precompiled) {
            total += u.modes.len;
        }
    }
    return total;
}

pub fn sourceSha256(src: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(src, &digest, .{});
    return digest;
}

/// Returns true iff `source` matches a `.precompiled` static unit in `units` that declares `mode`.
/// Checks pointer+length fast path first (covers all `.rodata` slices), then exact byte match
/// (covers runtime-assembled copies such as `assembleFormatsMsl` / `assembleSmokeMsl`).
pub fn expectsPrecompiled(source: []const u8, mode: MathMode) bool {
    for (units) |u| {
        if (u.aot != .precompiled) continue;
        if (source.len == u.source.len) {
            if (source.ptr == u.source.ptr or std.mem.eql(u8, source, u.source)) {
                return supportsMode(u.id, mode);
            }
        }
    }
    return false;
}

/// Returns true iff `mode` is declared in `unit.modes` for `id`.
pub fn supportsMode(id: UnitId, mode: MathMode) bool {
    const u = get(id);
    for (u.modes) |m| {
        if (m == mode) return true;
    }
    return false;
}
