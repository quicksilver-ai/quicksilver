// SPDX-License-Identifier: Apache-2.0
//! Single authoritative comptime table of static Metal kernel units and compile options.
//!
//! Both the host AOT precompiler (`scripts/qs_aot.zig`) and the runtime (`quicksilver`)
//! read this exact table so unit membership, exact source bytes, math modes, Metal std,
//! and compiler macros cannot drift apart.

const std = @import("std");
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

/// AOT Metal compile options (math mode + preprocessor macros + declared std).
/// Macros and math modes mirror `src/c/qs_metal.m` JIT compilation; Slice 2 unifies
/// JIT and AOT option generation through the C ABI.
pub const CompileOptions = struct {
    std_flag: []const u8,
    min_os_flag: []const u8,
    metal_math_mode_flag: []const u8,
    legacy_math_mode_flag: []const u8,
    fallback_fast_math_flag: []const u8,
    macros: []const []const u8,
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
            .lang_ver = metal_std.langVer(),
        },
        .mlx_safe => .{
            .std_flag = metal_std.stdFlag(),
            .min_os_flag = metal_std.minOsFlag(),
            .metal_math_mode_flag = "-fmetal-math-mode=safe",
            .legacy_math_mode_flag = "-fmath-mode=safe",
            .fallback_fast_math_flag = "-fno-fast-math",
            .macros = &.{ "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1" },
            .lang_ver = metal_std.langVer(),
        },
        .fast => .{
            .std_flag = metal_std.stdFlag(),
            .min_os_flag = metal_std.minOsFlag(),
            .metal_math_mode_flag = "-fmetal-math-mode=fast",
            .legacy_math_mode_flag = "-fmath-mode=fast",
            .fallback_fast_math_flag = "-ffast-math",
            .macros = &.{"-DQS_FAST_MATH=1"},
            .lang_ver = metal_std.langVer(),
        },
        .relaxed => .{
            .std_flag = metal_std.stdFlag(),
            .min_os_flag = metal_std.minOsFlag(),
            .metal_math_mode_flag = "-fmetal-math-mode=relaxed",
            .legacy_math_mode_flag = "-fmath-mode=relaxed",
            .fallback_fast_math_flag = "-fno-fast-math",
            .macros = &.{},
            .lang_ver = metal_std.langVer(),
        },
    };
}

pub const UnitId = enum {
    qs_nax_ops,
    qs_mlx_nax_qmm,
    qs_mlx_nax_sdpa,
    qs_mlx_nax_gemm_thin,
    qs_mxfp,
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

/// Single authoritative table of all static Metal compilation units.
/// Covers all 14 static units (4 remaining legacy `src/metal` units +
/// 6 `quickgroup-ops` units + 2 `quickgroup-llm` units + `quickgroup-formats` + `quickgroup-common` smoke).
pub const units = [_]Unit{
    .{
        .id = .qs_nax_ops,
        .name = "qs_nax_ops.metal",
        .source = kg_nax.NAX_OPS_MSL,
        .modes = &.{.precise},
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_qmm,
        .name = "qs_mlx_nax_qmm.metal",
        .source = kg_nax.QMM_MSL,
        .modes = &.{.precise},
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_sdpa,
        .name = "qs_mlx_nax_sdpa.metal",
        .source = kg_nax.SDPA_MSL,
        .modes = &.{.precise},
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mlx_nax_gemm_thin,
        .name = "qs_mlx_nax_gemm_thin.metal",
        .source = kg_nax.GEMM_THIN_MSL,
        .modes = &.{.precise},
        .metal_std = .metal4_0,
    },
    .{
        .id = .qs_mxfp,
        .name = "qs_mxfp.metal",
        .source = @embedFile("metal/qs_mxfp.metal"),
        .modes = &.{ .precise, .fast },
        .metal_std = .metal4_0,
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
        .modes = &.{.precise},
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
