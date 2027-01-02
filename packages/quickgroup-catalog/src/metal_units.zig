// SPDX-License-Identifier: Apache-2.0
//! Single authoritative comptime table of static Metal kernel units and compile options.
//!
//! Static unit metadata (`UnitId`, `static_units`, and flattened Stock MLX MSL wrappers) is
//! generated at build time by `packages/quickgroup-common/metal_flatten.zig` from per-unit `*.unit` sidecars under
//! `packages/quickgroup-*/kernels/**` (`#1424`). Both the host AOT precompiler (`qs_aot.zig`) and the
//! runtime (`quicksilver`) read this exact table so unit membership, exact source bytes, math
//! modes, Metal std, and compiler macros cannot drift apart.

const std = @import("std");
const builtin = @import("builtin");
const math_mode = @import("math_mode");
pub const ops_kernels = kg_ops.ops_kernels;
pub const mlx_nax_qmm_kernels = kg_ops.mlx_nax_qmm_kernels;
pub const llm_linear_kernels = @import("llm_linear_kernels.zig");
pub const ext_llm_kernels = kg_llm.llm_kernels;
pub const kv_kernels = kg_llm.kv_kernels;
pub const compiled_kernels = @import("compiled_kernels.zig");
const gen_units = @import("generated_metal_units");
const kg_elem = @import("quickgroup_elem");
const kg_llm = @import("quickgroup_llm");
const kg_ops = @import("quickgroup_ops");
const kg_nax = @import("quickgroup_nax");
const kg_formats_msl = @import("quickgroup_formats_msl");
const kg_common_smoke_msl = @import("quickgroup_common_smoke_msl");
const kg_fusion_msl = @import("quickgroup_fusion_msl");
const kg_fusion_standalone_msl = @import("quickgroup_fusion_standalone_msl");

/// Single-owner math-mode and Metal-std definitions re-exported from `packages/quicksilver-core/backend/math_mode.zig`.
pub const MIN_MACOS = math_mode.MIN_MACOS;
pub const MetalStd = math_mode.MetalStd;
pub const MathMode = math_mode.MathMode;
pub const MetalApiMathMode = math_mode.MetalApiMathMode;
pub const MetalFpFunctions = math_mode.MetalFpFunctions;
pub const MACRO_REQUIRE_PRECISE = math_mode.MACRO_REQUIRE_PRECISE;
pub const MACRO_FP_CONTRACT_ON = math_mode.MACRO_FP_CONTRACT_ON;
pub const MACRO_FAST_MATH = math_mode.MACRO_FAST_MATH;
pub const CompileOptions = math_mode.MetalCompileOptions;

pub const AotPolicy = enum {
    precompiled,
    jit_only,
};

/// Single authoritative owner of Metal AOT and JIT compile options (delegates to `math_mode.zig`).
/// Both `qs_aot.zig` (AOT) and `packages/quicksilver-core/backend/metal.zig` -> `packages/quicksilver-core/c/qs_metal.m` (JIT)
/// consume this function directly.
pub fn compileOptions(mode: MathMode, metal_std: MetalStd) CompileOptions {
    return math_mode.metalCompileOptions(mode, metal_std);
}

pub const UnitId = gen_units.UnitId;

/// Flattened Stock MLX v0.33.0 indexing headers for counted runtime-compile tail (#1369).
pub const INDEXING_JIT_PREAMBLE_MSL: []const u8 = gen_units.INDEXING_JIT_PREAMBLE_MSL;

/// Flattened MLX v0.33.0 operator headers for the kernels of `mlx_compile` (#1351).
pub const COMPILED_JIT_PREAMBLE_MSL: []const u8 = gen_units.COMPILED_JIT_PREAMBLE_MSL;

/// Single-owner non-finite propagation header (`packages/qs_nonfinite/qs_nonfinite.h`), shared via `quickgroup_common_header`.
pub const QS_NONFINITE_HEADER: []const u8 = @import("quickgroup_common_header").QS_NONFINITE_HEADER;

pub const HeaderInput = kg_llm.HeaderInput;
pub const BufferSlot = kg_fusion_msl.BufferSlot;

/// Build-generated KGDAG launch parameter structs emitted by `qs-fusion-gen` from
/// `quickgroup_fusion.mlx_compiled_graphs` single-owner `HostParamsType`s (`#519`, `#1351`).
pub const MlxElemContigParams = kg_fusion_msl.MlxElemContigParams;

/// Single-owner launch chooser for KGDAG contiguous elementwise kernels (`qs_fus__mlx_u1_*` /
/// `qs_fus__mlx_b2_*`, `MlxElemContigParams`). Both `quickgroup-ops-host` (`ops.gelu*`) and
/// `quickmlx` (`kgdag_compiled`) consume this chooser so WPT, wide (`vn`/`vvn`) threshold,
/// and 1D launch geometry cannot drift apart.
pub const MLX_ELEM_WPT_THRESHOLD: u32 = 1 << 16;

/// Upper bound on total elements handled by 32-bit KGDAG index math (`base + WPT` never wraps `u32`).
pub const MLX_ELEM_MAX_CONTIG_ELEMS: u32 = std.math.maxInt(u32) - 4;

pub const MlxElemContigLaunch = struct {
    wide: bool,
    wpt: u32,
    nthreads: u32,
    tg: u32,
};

pub fn mlxElemContigWpt(elem_bytes: usize, wide: bool) u32 {
    if (!wide) return 1;
    return switch (elem_bytes) {
        2 => 4, // bf16 / f16
        4 => 2, // f32
        else => 1,
    };
}

pub fn planMlxElemContigLaunch(total: u32, elem_bytes: usize, max_tg_threads: u32) MlxElemContigLaunch {
    const wide = total >= MLX_ELEM_WPT_THRESHOLD;
    const wpt = mlxElemContigWpt(elem_bytes, wide);
    const nthreads: u32 = @intCast((@as(u64, total) + wpt - 1) / wpt);
    const tg: u32 = @min(nthreads, max_tg_threads);
    return .{ .wide = wide, .wpt = wpt, .nthreads = nthreads, .tg = tg };
}
pub const MlxSwigluOaiContigParams = kg_fusion_msl.MlxSwigluOaiContigParams;
pub const MlxGdnGParams = kg_fusion_msl.MlxGdnGParams;
pub const MlxStrided1Params = kg_fusion_msl.MlxStrided1Params;
pub const MlxStrided2Params = kg_fusion_msl.MlxStrided2Params;
pub const MlxSwigluOaiStridedParams = kg_fusion_msl.MlxSwigluOaiStridedParams;
pub const OpsMatmulParams = kg_fusion_msl.OpsMatmulParams;
pub const MlxQ4SwigluNaxParams = kg_fusion_msl.MlxQ4SwigluNaxParams;
pub const MlxQ4SwigluQmvParams = kg_fusion_msl.MlxQ4SwigluQmvParams;
pub const OpsRmsNormParams = kg_fusion_msl.OpsRmsNormParams;
pub const OpsRopeStaticParams = kg_fusion_msl.OpsRopeStaticParams;
pub const OpsRopeDynamicParams = kg_fusion_msl.OpsRopeDynamicParams;
pub const OpsReduceParams = kg_fusion_msl.OpsReduceParams;
pub const ElemGatherMmParams = kg_fusion_msl.ElemGatherMmParams;
pub const ElemGatherQmmAffineParams = kg_fusion_msl.ElemGatherQmmAffineParams;
pub const LlmArgmaxParams = kg_fusion_msl.LlmArgmaxParams;
pub const LlmGdnStepParams = kg_fusion_msl.LlmGdnStepParams;
pub const LlmCombineParams = kg_fusion_msl.LlmCombineParams;
pub const LlmPagedAppendParams = kg_fusion_msl.LlmPagedAppendParams;
pub const LlmKvCowCopyParams = kg_fusion_msl.LlmKvCowCopyParams;
pub const LlmGateUpParams = kg_fusion_msl.LlmGateUpParams;
pub const LlmMoeRouteF32Params = kg_fusion_msl.LlmMoeRouteF32Params;
pub const LlmMoeRouteBf16Params = kg_fusion_msl.LlmMoeRouteBf16Params;
pub const LlmRopePagedKvParams = kg_fusion_msl.LlmRopePagedKvParams;
pub const LlmRopePositionsParams = kg_fusion_msl.LlmRopePositionsParams;
pub const LlmPagedGqaAttnParams = kg_fusion_msl.LlmPagedGqaAttnParams;
pub const LlmDenseGqaAttnParams = kg_fusion_msl.LlmDenseGqaAttnParams;
pub const LlmRmsNormResidualParams = kg_fusion_msl.LlmRmsNormResidualParams;

pub const Unit = struct {
    id: ?UnitId = null,
    name: []const u8,
    fn_name: ?[:0]const u8 = null,
    entries: []const [:0]const u8 = &.{},
    headers: []const HeaderInput = &.{},
    source: []const u8,
    modes: []const MathMode,
    prewarm_modes: []const MathMode = &.{},
    metal_std: MetalStd,
    aot: AotPolicy = .precompiled,
    jit_reason: ?[]const u8 = null,
    is_generated: bool = false,
    is_stock_mlx: bool = false,
    buffers: []const BufferSlot = &.{},
    params_buffer_index: ?u32 = null,
};

/// Single-owner mapping from `quickgroup_llm.UnitMathMode` to `MathMode`.
/// `mlx_safe` is Metal-only (`MTLMathModeSafe` + `QS_FP_CONTRACT_ON=1`); non-Metal backends
/// resolve `.mlx_safe` to `.precise`.
pub fn llmUnitMathMode(is_metal: bool, declared: kg_llm.UnitMathMode) MathMode {
    return switch (declared) {
        .precise => .precise,
        .mlx_safe => if (is_metal) .mlx_safe else .precise,
        .mlx_stock => if (is_metal) .mlx_stock else .precise,
    };
}

/// Single-owner tile geometry for NAX BF16 split-K and fused GEMM specializations
/// (shared with `packages/quickgroup-ops-host/src/mlx_nax_gemm.zig` so AOT unit instantiation and runtime dispatch cannot drift).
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

const nax_splitk_accum_msl: []const u8 = kg_nax.SPLITK_ACCUM_MSL;

/// Static Metal compilation units generated from per-unit `*.unit` sidecars under `packages/quickgroup-*/kernels/**` (`#1424`).
pub const static_units = gen_units.makeStaticUnits(.{
    .Unit = Unit,
    .kg_elem = kg_elem,
    .kg_llm = kg_llm,
    .kg_ops = kg_ops,
    .kg_nax = kg_nax,
    .kg_formats_msl = kg_formats_msl,
    .kg_common_smoke_msl = kg_common_smoke_msl,
    .kg_fusion_standalone_msl = kg_fusion_standalone_msl,
    .nax_gemm_splitk_all_msl = nax_gemm_splitk_all_msl,
    .nax_gemm_fused_all_msl = nax_gemm_fused_all_msl,
    .nax_splitk_accum_msl = nax_splitk_accum_msl,
});

pub fn fusionMathMode(m: kg_fusion_msl.MathMode) MathMode {
    return switch (m) {
        .fast => .fast,
        .precise => .precise,
        .mlx_safe => .mlx_safe,
        .mlx_stock => .mlx_stock,
    };
}

fn fusionMetalStd(s: kg_fusion_msl.MetalStd) MetalStd {
    return switch (s) {
        .metal3_2 => .metal3_2,
        .metal4_0 => .metal4_0,
    };
}

fn fusionModesSlice(comptime src_modes: []const kg_fusion_msl.MathMode) []const MathMode {
    comptime {
        var arr: [src_modes.len]MathMode = undefined;
        for (src_modes, 0..) |m, i| {
            arr[i] = fusionMathMode(m);
        }
        const final = arr;
        return &final;
    }
}

pub const generated_fusion_unit_count: usize = kg_fusion_msl.units.len;

/// Single authoritative table of ALL Metal compilation units — static kernel groups AND
/// generated fusion units (`qs-fusion-gen --device-msl`, #851). No second list exists:
/// both `qs_aot.zig` (AOT precompile) and runtime `expectsPrecompiled` consume this table.
pub const units: [static_units.len + kg_fusion_msl.units.len]Unit = blk: {
    @setEvalBranchQuota(2_000_000);
    var all: [static_units.len + kg_fusion_msl.units.len]Unit = undefined;
    for (static_units, 0..) |u, i| {
        all[i] = u;
    }
    for (kg_fusion_msl.units, 0..) |fu, i| {
        all[static_units.len + i] = .{
            .id = null,
            .name = fu.name,
            .fn_name = fu.fn_name,
            .source = fu.source,
            .modes = fusionModesSlice(fu.modes),
            .metal_std = fusionMetalStd(fu.metal_std),
            .aot = .precompiled,
            .is_generated = true,
            .buffers = fu.buffers,
            .params_buffer_index = fu.params_buffer_index,
        };
    }
    break :blk all;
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
    @setEvalBranchQuota(2_000_000);
    for (units, 0..) |u, idx| {
        if (u.modes.len == 0) @compileError("metal_units: unit '" ++ u.name ++ "' has empty modes list");
        var matched = false;
        for (METAL_SOURCE_SUFFIXES) |suf| {
            if (std.mem.endsWith(u8, u.name, suf)) {
                matched = true;
                break;
            }
        }
        if (!matched) @compileError("metal_units: unit '" ++ u.name ++ "' suffix missing from METAL_SOURCE_SUFFIXES");
        for (units[0..idx]) |prev| {
            if (std.mem.eql(u8, prev.name, u.name)) {
                @compileError("metal_units: duplicate unit name '" ++ u.name ++ "'");
            }
        }
    }
}

pub fn get(id: UnitId) Unit {
    for (static_units) |u| {
        if (u.id == id) return u;
    }
    unreachable;
}

/// Look up a generated KGDAG fusion unit by its entry symbol (`qs_fus__<graph id>`).
pub fn fusionUnitFor(fn_name: []const u8) ?Unit {
    for (units[static_units.len..]) |u| {
        if (std.mem.eql(u8, u.fn_name.?, fn_name)) return u;
    }
    return null;
}

/// Primary (safe/default) math mode declared for `id` in `static_units`.
pub fn primaryMode(id: UnitId) MathMode {
    return get(id).modes[0];
}

/// Comptime lookup of a generated KGDAG fusion unit by entry function name (`qs_fus__*`).
/// Returns `null` only in host-bootstrap builds where `fusion_metal_units` is empty.
pub fn findGeneratedUnit(comptime fn_name: [:0]const u8) ?Unit {
    comptime {
        @setEvalBranchQuota(2_000_000);
        for (units) |u| {
            if (!u.is_generated) continue;
            if (u.fn_name) |f| {
                if (std.mem.eql(u8, f, fn_name)) return u;
            }
        }
        return null;
    }
}

/// Comptime lookup of a named Metal buffer slot index on a generated KGDAG fusion unit.
pub fn bufferSlot(comptime u: Unit, comptime name: []const u8) u32 {
    comptime {
        for (u.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) return b.index;
        }
        @compileError("metal_units.bufferSlot: unknown buffer '" ++ name ++ "' on unit '" ++ u.name ++ "'");
    }
}

/// Comptime lookup of the build-derived `Params` extern struct emitted by `qs-fusion-gen`
/// for a generated KGDAG fusion unit (carrying `qs_kernel_abi = .generated`, #519/#111).
pub fn FusionParams(comptime u: Unit) type {
    return kg_fusion_msl.ParamsType(u.name);
}

/// Look up a generated KGDAG fusion unit by its exact entry symbol (`qs_fus__<id>`).
pub fn findFusion(fn_name_z: [:0]const u8) ?Unit {
    for (units[static_units.len..]) |u| {
        if (u.fn_name) |f| {
            if (std.mem.eql(u8, f, fn_name_z)) return u;
        }
    }
    return null;
}

/// Comptime-checked lookup for a generated KGDAG fusion unit by exact entry symbol (`qs_fus__<id>`).
pub fn getFusion(comptime fn_name_z: [:0]const u8) Unit {
    return comptime blk: {
        @setEvalBranchQuota(2_000_000);
        for (units[static_units.len..]) |u| {
            if (u.fn_name) |f| {
                if (std.mem.eql(u8, f, fn_name_z)) break :blk u;
            }
        }
        @compileError("metal_units.getFusion: unknown generated fusion entry '" ++ fn_name_z ++ "'");
    };
}

/// Union of every runtime-declared KGDAG kernel across all zero-import owner manifests
/// (`ops_kernels`, `mlx_nax_qmm_kernels`, `llm_linear_kernels`, `ext_llm_kernels`,
/// `kv_kernels`, `compiled_kernels`).
pub const CORE_RUNTIME_DECLARED_KERNELS =
    ops_kernels.USED_KERNELS ++
    mlx_nax_qmm_kernels.USED_KERNELS ++
    llm_linear_kernels.USED_KERNELS ++
    ext_llm_kernels.USED_KERNELS ++
    kv_kernels.USED_KERNELS;

pub const ALL_RUNTIME_DECLARED_KERNELS =
    CORE_RUNTIME_DECLARED_KERNELS ++
    compiled_kernels.USED_KERNELS;

var g_declared_dispatched: [ALL_RUNTIME_DECLARED_KERNELS.len]std.atomic.Value(bool) = @splat(.init(false));

fn declaredIndexComptime(comptime list: []const [:0]const u8, comptime fn_name: [:0]const u8) ?usize {
    comptime {
        @setEvalBranchQuota(500_000);
        for (list, 0..) |name, idx| {
            if (std.mem.eql(u8, name, fn_name)) return idx;
        }
        return null;
    }
}

fn recordDeclaredDispatchRuntime(fn_name: []const u8) void {
    if (comptime !builtin.is_test) return;
    for (ALL_RUNTIME_DECLARED_KERNELS, 0..) |name, idx| {
        if (std.mem.eql(u8, name, fn_name)) {
            g_declared_dispatched[idx].store(true, .monotonic);
            return;
        }
    }
}

/// Comptime-checked lookup restricted strictly to `declared` (`USED_KERNELS` of the calling
/// runtime module). Asking for a kernel not in `declared` — or a declared kernel missing from
/// generated `fusion_metal_units` — fails compilation immediately.
pub fn getDeclared(comptime declared: []const [:0]const u8, comptime fn_name_z: [:0]const u8) Unit {
    const unit = comptime blk: {
        @setEvalBranchQuota(2_000_000);
        if (declaredIndexComptime(declared, fn_name_z) == null) {
            @compileError("metal_units.getDeclared: kernel '" ++ fn_name_z ++ "' is not declared in owner USED_KERNELS");
        }
        for (units[static_units.len..]) |u| {
            if (u.fn_name) |f| {
                if (std.mem.eql(u8, f, fn_name_z)) break :blk u;
            }
        }
        @compileError("metal_units.getDeclared: declared kernel '" ++ fn_name_z ++ "' missing from generated fusion_metal_units");
    };
    if (comptime builtin.is_test) {
        if (comptime declaredIndexComptime(&ALL_RUNTIME_DECLARED_KERNELS, fn_name_z)) |idx| {
            g_declared_dispatched[idx].store(true, .monotonic);
        }
    }
    return unit;
}

/// Records a dispatch of a compile-time-known declared runtime kernel in test builds.
pub fn recordDeclaredDispatch(comptime fn_name_z: [:0]const u8) void {
    if (comptime builtin.is_test) {
        if (comptime declaredIndexComptime(&ALL_RUNTIME_DECLARED_KERNELS, fn_name_z)) |idx| {
            g_declared_dispatched[idx].store(true, .monotonic);
        }
    }
}

/// Pure-comptime declared lookup returning `null` only in host-bootstrap builds where
/// `fusion_metal_units` is the empty stub (`kg_fusion_msl.units.len == 0`).
pub fn declaredUnitBootstrapSafe(comptime declared: []const [:0]const u8, comptime fn_name_z: [:0]const u8) ?Unit {
    comptime {
        @setEvalBranchQuota(2_000_000);
        if (declaredIndexComptime(declared, fn_name_z) == null) {
            @compileError("metal_units.declaredUnitBootstrapSafe: kernel '" ++ fn_name_z ++ "' is not declared in owner USED_KERNELS");
        }
        if (kg_fusion_msl.units.len == 0) return null;
        for (units[static_units.len..]) |u| {
            if (u.fn_name) |f| {
                if (std.mem.eql(u8, f, fn_name_z)) return u;
            }
        }
        @compileError("metal_units.declaredUnitBootstrapSafe: declared kernel '" ++ fn_name_z ++ "' missing from generated fusion_metal_units");
    }
}

/// Same comptime enforcement as `getDeclared`, returning `null` only in host-bootstrap builds
/// where `fusion_metal_units` is the empty stub (`kg_fusion_msl.units.len == 0`).
pub fn findDeclaredBootstrapSafe(comptime declared: []const [:0]const u8, comptime fn_name_z: [:0]const u8) ?Unit {
    const unit = comptime declaredUnitBootstrapSafe(declared, fn_name_z) orelse return null;
    recordDeclaredDispatch(fn_name_z);
    return unit;
}

/// Runtime lookup over a closed comptime `declared` manifest (`USED_KERNELS`).
/// Asserts at compile time (outside bootstrap stub builds) that every entry in `declared` was
/// generated into `fusion_metal_units`, and refuses any runtime name not listed in `declared`.
pub fn findDeclared(comptime declared: []const [:0]const u8, fn_name_z: [:0]const u8) ?Unit {
    comptime {
        @setEvalBranchQuota(2_000_000);
        if (kg_fusion_msl.units.len > 0) {
            for (declared) |name| {
                var found = false;
                for (units[static_units.len..]) |u| {
                    if (u.fn_name) |f| {
                        if (std.mem.eql(u8, f, name)) {
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) {
                    @compileError("metal_units.findDeclared: declared kernel '" ++ name ++ "' missing from generated fusion_metal_units");
                }
            }
        }
    }
    for (declared) |allowed| {
        if (std.mem.eql(u8, allowed, fn_name_z)) {
            const u = findFusion(fn_name_z) orelse return null;
            recordDeclaredDispatchRuntime(fn_name_z);
            return u;
        }
    }
    return null;
}

pub const DeclaredDispatchSummary = struct {
    declared_core: usize,
    dispatched_core: usize,
    declared_mlx: usize,
    dispatched_mlx: usize,
};

/// Returns test-run dispatch coverage counts across all declared runtime kernels.
pub fn declaredDispatchSummary() DeclaredDispatchSummary {
    var disp_core: usize = 0;
    for (0..CORE_RUNTIME_DECLARED_KERNELS.len) |i| {
        if (g_declared_dispatched[i].load(.monotonic)) disp_core += 1;
    }
    var disp_mlx: usize = 0;
    for (CORE_RUNTIME_DECLARED_KERNELS.len..ALL_RUNTIME_DECLARED_KERNELS.len) |i| {
        if (g_declared_dispatched[i].load(.monotonic)) disp_mlx += 1;
    }
    return .{
        .declared_core = CORE_RUNTIME_DECLARED_KERNELS.len,
        .dispatched_core = disp_core,
        .declared_mlx = compiled_kernels.USED_KERNELS.len,
        .dispatched_mlx = disp_mlx,
    };
}

/// Logs an informational report of declared runtime kernels not yet dispatched in the current
/// test process so unused manifest entries are visible without failing filtered test runs.
pub fn logUntestedDeclaredKernels() void {
    const s = declaredDispatchSummary();
    std.debug.print(
        "[declared-kernels] core={d}/{d} dispatched, mlx_fusions={d}/{d} dispatched\n",
        .{ s.dispatched_core, s.declared_core, s.dispatched_mlx, s.declared_mlx },
    );
    var untested_core: usize = 0;
    for (0..CORE_RUNTIME_DECLARED_KERNELS.len) |i| {
        if (!g_declared_dispatched[i].load(.monotonic)) {
            if (untested_core == 0) std.debug.print("[declared-kernels] untested core:", .{});
            std.debug.print(" {s}", .{CORE_RUNTIME_DECLARED_KERNELS[i]});
            untested_core += 1;
        }
    }
    if (untested_core > 0) std.debug.print("\n", .{});
}

/// Single-owner lookup from a `quickgroup-elem` kernel entry name to its `metal_units.Unit`
/// (carrying both generated MSL source and declared math modes).
pub fn elemUnitFor(fn_name: []const u8) ?Unit {
    if (!kg_elem.isEntry(fn_name)) return null;
    for (units[static_units.len..]) |u| {
        if (u.fn_name) |f| {
            if (std.mem.eql(u8, f, fn_name)) return u;
        }
    }
    return null;
}

pub fn expectedStaticPrecompiledEntryCount() usize {
    var total: usize = 0;
    for (static_units) |u| {
        if (u.aot == .precompiled) {
            total += u.modes.len;
        }
    }
    return total;
}

pub fn expectedGeneratedPrecompiledEntryCount() usize {
    var total: usize = 0;
    for (units) |u| {
        if (u.is_generated and u.aot == .precompiled) {
            total += u.modes.len;
        }
    }
    return total;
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

pub const PrewarmEntry = struct {
    id: UnitId,
    mode: MathMode,
    metal_std: MetalStd,
};

/// Build-generated list of static Metal `(UnitId, MathMode)` entries marked `prewarm = ...`
/// in their `.unit` sidecars (`#1477`). Single owner shared by `qs_aot.zig` and
/// `packages/quickmlx/src/prewarm.zig`.
pub const prewarm_units: []const PrewarmEntry = blk: {
    @setEvalBranchQuota(2_000_000);
    var count: usize = 0;
    for (static_units) |u| {
        if (u.aot == .precompiled and u.id != null) {
            count += u.prewarm_modes.len;
        }
    }
    var out: [count]PrewarmEntry = undefined;
    var i: usize = 0;
    for (static_units) |u| {
        if (u.aot == .precompiled) {
            if (u.id) |uid| {
                for (u.prewarm_modes) |pm| {
                    out[i] = .{ .id = uid, .mode = pm, .metal_std = u.metal_std };
                    i += 1;
                }
            }
        }
    }
    const final = out;
    break :blk &final;
};

pub fn unitPrewarmsMode(u: Unit, mode: MathMode) bool {
    for (u.prewarm_modes) |m| {
        if (m == mode) return true;
    }
    return false;
}

pub fn unitSupportsMode(u: Unit, mode: MathMode) bool {
    for (u.modes) |m| {
        if (m == mode) return true;
    }
    return false;
}

/// Looks up the declared `MetalStd` for a cataloged unit matching `source` (pointer+len fast
/// path first, then exact byte match). Returns `null` for undeclared custom kernels, which
/// continue to compile at the device's observed language version.
pub fn declaredMetalStd(source: []const u8) ?MetalStd {
    for (units) |u| {
        if (source.len == u.source.len) {
            if (source.ptr == u.source.ptr or std.mem.eql(u8, source, u.source)) {
                return u.metal_std;
            }
        }
    }
    return null;
}

/// Returns the exact declared `MTLLanguageVersion` for a cataloged unit matching `source`,
/// or `null` for undeclared custom kernels.
pub fn declaredLangVer(source: []const u8) ?u32 {
    return if (declaredMetalStd(source)) |ms| ms.langVer() else null;
}

/// Returns true iff `source` matches a `.precompiled` unit (static or generated fusion) in `units`
/// that declares `mode`. Checks pointer+length fast path first (covers all `.rodata` slices), then
/// exact byte match (covers runtime-assembled copies such as `assembleFormatsMsl` / `assembleSmokeMsl`).
pub fn expectsPrecompiled(source: []const u8, mode: MathMode) bool {
    for (units) |u| {
        if (u.aot != .precompiled) continue;
        if (source.len == u.source.len) {
            if (source.ptr == u.source.ptr or std.mem.eql(u8, source, u.source)) {
                return unitSupportsMode(u, mode);
            }
        }
    }
    return false;
}

/// Returns true iff `mode` is declared in `unit.modes` for `id`.
pub fn supportsMode(id: UnitId, mode: MathMode) bool {
    return unitSupportsMode(get(id), mode);
}

fn isIdentChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
}

fn skipWsAndComments(src: []const u8, start: usize) usize {
    var i = start;
    while (i < src.len) {
        if (src[i] == ' ' or src[i] == '\t' or src[i] == '\r') {
            i += 1;
        } else if (src[i] == '\\' and i + 1 < src.len and src[i + 1] == '\n') {
            i += 2;
        } else if (src[i] == '\\' and i + 2 < src.len and src[i + 1] == '\r' and src[i + 2] == '\n') {
            i += 3;
        } else if (src[i] == '/' and i + 1 < src.len and src[i + 1] == '*') {
            i += 2;
            while (i + 1 < src.len and !(src[i] == '*' and src[i + 1] == '/')) : (i += 1) {}
            if (i + 1 < src.len) i += 2 else i = src.len;
        } else {
            break;
        }
    }
    return i;
}

fn parseDecU32(src: []const u8, start: usize) ?struct { val: u32, end: usize } {
    var i = start;
    if (i >= src.len or !std.ascii.isDigit(src[i])) return null;
    var val: u32 = 0;
    while (i < src.len and std.ascii.isDigit(src[i])) : (i += 1) {
        val = std.math.mul(u32, val, 10) catch return null;
        val = std.math.add(u32, val, @as(u32, src[i] - '0')) catch return null;
    }
    // Optional integer suffix (u/U/l/L)
    while (i < src.len and (src[i] == 'u' or src[i] == 'U' or src[i] == 'l' or src[i] == 'L')) : (i += 1) {}
    if (i < src.len and isIdentChar(src[i])) return null;
    return .{ .val = val, .end = i };
}

fn isPrecededByDefined(expr: []const u8, pos: usize) bool {
    // Walk backwards over spaces/tabs/comments and an optional '('.
    var i = pos;
    while (i > 0 and (expr[i - 1] == ' ' or expr[i - 1] == '\t')) : (i -= 1) {}
    if (i > 0 and expr[i - 1] == '(') {
        i -= 1;
        while (i > 0 and (expr[i - 1] == ' ' or expr[i - 1] == '\t')) : (i -= 1) {}
    }
    const kw = "defined";
    if (i < kw.len) return false;
    if (!std.mem.eql(u8, expr[i - kw.len .. i], kw)) return false;
    if (i > kw.len and isIdentChar(expr[i - kw.len - 1])) return false;
    return true;
}

/// Returns true iff `expr` (the condition of a `#if` or `#elif` directive) contains any
/// `__METAL_VERSION__` test that could evaluate differently between Metal 3.2 (`320`) and
/// Metal 4.0+ (`>= 400`). Fail-closed: only `defined(__METAL_VERSION__)` and monotonic
/// lower-bound checks satisfied by Metal 3.2 (`>= N` with `N <= 320`, `> N` with `N < 320`,
/// or the symmetric `N <= __METAL_VERSION__` / `N < __METAL_VERSION__`) are accepted.
fn directiveExprDiffersAbove320(expr: []const u8) bool {
    const needle = "__METAL_VERSION__";
    var scan: usize = 0;
    while (std.mem.indexOfPos(u8, expr, scan, needle)) |pos| {
        scan = pos + needle.len;
        const left_ok = (pos == 0) or !isIdentChar(expr[pos - 1]);
        const right_ok = (scan == expr.len) or !isIdentChar(expr[scan]);
        if (!left_ok or !right_ok) continue;

        if (isPrecededByDefined(expr, pos)) continue;

        // Check right-hand form: `__METAL_VERSION__ >= N` (N <= 320) or `> N` (N < 320).
        const r = skipWsAndComments(expr, scan);
        if (r + 1 < expr.len and expr[r] == '>' and expr[r + 1] == '=') {
            const ns = skipWsAndComments(expr, r + 2);
            if (parseDecU32(expr, ns)) |num| {
                if (num.val <= 320) continue;
            }
            return true;
        }
        if (r < expr.len and expr[r] == '>' and (r + 1 >= expr.len or expr[r + 1] != '>')) {
            const ns = skipWsAndComments(expr, r + 1);
            if (parseDecU32(expr, ns)) |num| {
                if (num.val < 320) continue;
            }
            return true;
        }

        // Check left-hand form: `N <= __METAL_VERSION__` (N <= 320) or `N < __METAL_VERSION__` (N < 320).
        var l = pos;
        while (l > 0 and (expr[l - 1] == ' ' or expr[l - 1] == '\t')) : (l -= 1) {}
        var op_strict_lt = false;
        var op_le = false;
        if (l >= 2 and expr[l - 2] == '<' and expr[l - 1] == '=') {
            op_le = true;
            l -= 2;
        } else if (l >= 1 and expr[l - 1] == '<' and (l < 2 or expr[l - 2] != '<')) {
            op_strict_lt = true;
            l -= 1;
        }
        if (op_le or op_strict_lt) {
            while (l > 0 and (expr[l - 1] == ' ' or expr[l - 1] == '\t')) : (l -= 1) {}
            var num_end = l;
            while (num_end > 0 and (expr[num_end - 1] == 'u' or expr[num_end - 1] == 'U' or expr[num_end - 1] == 'l' or expr[num_end - 1] == 'L')) : (num_end -= 1) {}
            var num_start = num_end;
            while (num_start > 0 and std.ascii.isDigit(expr[num_start - 1])) : (num_start -= 1) {}
            if (num_start < num_end and (num_start == 0 or !isIdentChar(expr[num_start - 1]))) {
                if (parseDecU32(expr, num_start)) |num| {
                    if ((op_le and num.val <= 320) or (op_strict_lt and num.val < 320)) continue;
                }
            }
        }
        return true;
    }
    return false;
}

/// Returns true iff `source` contains any `#if` / `#elif` preprocessor guard on
/// `__METAL_VERSION__` that evaluates differently between Metal 3.2 (`320`) and Metal 4.0+
/// (`>= 400`). Used to guarantee that Metal 3.2 units produce identical semantics whether
/// AOT-compiled at `-std=metal3.2` or JIT-compiled at a Metal 4.x device language version (#1644).
pub fn hasMetalVersionGuardAbove320(source: []const u8) bool {
    var i: usize = 0;
    var at_line_start = true;
    var in_block_comment = false;

    while (i < source.len) {
        if (in_block_comment) {
            if (source[i] == '*' and i + 1 < source.len and source[i + 1] == '/') {
                in_block_comment = false;
                i += 2;
            } else {
                if (source[i] == '\n') at_line_start = true;
                i += 1;
            }
            continue;
        }
        if (source[i] == '/' and i + 1 < source.len and source[i + 1] == '*') {
            in_block_comment = true;
            i += 2;
            continue;
        }
        if (source[i] == '/' and i + 1 < source.len and source[i + 1] == '/') {
            while (i < source.len and source[i] != '\n') : (i += 1) {}
            continue;
        }
        if (source[i] == '\n') {
            at_line_start = true;
            i += 1;
            continue;
        }
        if (at_line_start and (source[i] == ' ' or source[i] == '\t' or source[i] == '\r')) {
            i += 1;
            continue;
        }
        if (at_line_start and source[i] == '#') {
            at_line_start = false;
            var d = skipWsAndComments(source, i + 1);
            const kw_start = d;
            while (d < source.len and std.ascii.isAlphabetic(source[d])) : (d += 1) {}
            const kw = source[kw_start..d];
            // Advance to end of logical preprocessor line (joining backslash-newline continuations).
            const expr_start = d;
            var expr_end = d;
            var in_line_comment = false;
            while (d < source.len) {
                if (in_line_comment) {
                    if (source[d] == '\n') break;
                    d += 1;
                    continue;
                }
                if (source[d] == '\\' and d + 1 < source.len and source[d + 1] == '\n') {
                    d += 2;
                    expr_end = d;
                    continue;
                }
                if (source[d] == '\\' and d + 2 < source.len and source[d + 1] == '\r' and source[d + 2] == '\n') {
                    d += 3;
                    expr_end = d;
                    continue;
                }
                if (source[d] == '/' and d + 1 < source.len and source[d + 1] == '/') {
                    in_line_comment = true;
                    d += 2;
                    continue;
                }
                if (source[d] == '\n') break;
                d += 1;
                expr_end = d;
            }
            if (std.mem.eql(u8, kw, "if") or std.mem.eql(u8, kw, "elif")) {
                if (directiveExprDiffersAbove320(source[expr_start..expr_end])) return true;
            }
            i = d;
            continue;
        }
        at_line_start = false;
        i += 1;
    }
    return false;
}
