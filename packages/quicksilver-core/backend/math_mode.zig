// SPDX-License-Identifier: Apache-2.0
//! Single authoritative owner of math-mode policy, target compiler flags, preprocessor
//! macros, Metal language-version constants, and order/group-to-mode resolution (#520 MM-1).
//!
//! Pure std-only module imported by:
//! - core types (`packages/quicksilver-core/types.zig`) and runtime backends (`packages/quicksilver-core/backend/metal.zig`, `packages/quicksilver-core/backend/cuda.zig`);
//! - Metal unit catalog and host AOT precompiler (`metal_units.zig` and `qs_aot.zig` in `packages/quickgroup-catalog/src/`);
//! - fusion contract and zero-overhead verification (`packages/quickgroup-fusion/src/contract.zig`,
//!   `tools/fusion_zero_overhead_check.zig`).
//!
//! Invariants:
//! - `MathMode` has NO `relaxed` variant (deleted under D3). Integer value `2` is permanently
//!   reserved and never reused so `fromInt(2)` / C ABI inputs fail closed.
//! - `MetalApiMathMode` and `MetalFpFunctions` carry Apple SDK `MTLMathMode` /
//!   `MTLMathFloatingPointFunctions` raw integer values, pinned via `_Static_assert` in
//!   `packages/quicksilver-core/c/qs_metal.m` and `comptime` checks in `packages/quicksilver-core/backend/metal.zig`.
//! - `MetalStd.langVer()` returns exact `MTLLanguageVersion` constants (`0x00030002`,
//!   `0x00040000`) with zero wildcard (`0`).

const std = @import("std");

/// Integer encoding shared with `packages/quicksilver-core/include/quicksilver_backend.h` / `packages/quicksilver-core/c/qs_metal.h` (`QS_MATH_*`).
/// Value `2` (formerly `relaxed`) is deleted and never reused to preserve fail-closed ABI refusal.
pub const MathMode = enum(c_int) {
    fast = 0,
    precise = 1,
    /// Metal-only: `MTLMathModeSafe` with FP contraction ON and default fast fp32 functions
    /// (matching Stock MLX runtime/served kernels). Refused on non-Metal targets and prebuilt binaries.
    mlx_safe = 3,
    /// Metal-only: `MTLMathModeSafe` with FP contraction ON and precise fp32 functions
    /// (matching Stock MLX's `-fno-fast-math` AOT metallib build, #562 D1 / #919).
    /// Refused on non-Metal targets and prebuilt binaries.
    mlx_stock = 4,

    pub fn name(self: MathMode) []const u8 {
        return @tagName(self);
    }

    pub fn fromInt(v: c_int) ?MathMode {
        return std.enums.fromInt(MathMode, v);
    }

    /// Map MLX 0.33.0 `fast::MathMode` C enum values (`0` = Safe -> `.mlx_safe`,
    /// `2` = Fast -> `.fast`) for user-supplied `mx.fast.metal_kernel` `compile_options`.
    /// Returns `null` for unsupported values (including `1` = Relaxed, removed under #520 D3).
    pub fn fromMlxCustomKernelMode(v: c_int) ?MathMode {
        return switch (v) {
            0 => .mlx_safe,
            2 => .fast,
            else => null,
        };
    }

    pub fn isMetalOnly(self: MathMode) bool {
        return self == .mlx_safe or self == .mlx_stock;
    }

    pub fn forbidsPrebuilt(self: MathMode) bool {
        return self != .fast;
    }
};

/// Reduction-order policy for deterministic kernels:
/// - `fast_lossless` (0, default): native Quicksilver fixed-order reductions (fastest, 0-ULP repeatable).
/// - `mlx` (1): MLX-matching reduction order for cross-engine parity verification.
pub const MathOrder = enum(u8) {
    fast_lossless = 0,
    mlx = 1,
};

/// First-class kernel group tag owning per-group D4 compile policy (`groupMathMode`).
/// Zero-default: every graph matrix entry must name its group explicitly.
pub const KernelGroup = enum {
    smoke,
    qwen4,
    nax_bf16,
    nax_int8,
    attn,
    attn_precise,
    native_precise,
    mlx_abi,
};

/// The oldest macOS that the precompiled Metal kernels support, and with them the libraries that hold them. The compiler
/// always gets it. Without it, a kernel is for the macOS of the SDK, and every older macOS refuses it.
/// The packaging scripts read it from this line (`qs_pkg_min_macos` in `scripts/package-lib.sh`).
pub const MIN_MACOS = "27.0";

/// Metal language standard declared per compilation unit.
pub const MetalStd = enum {
    metal3_2,
    metal4_0,

    pub fn stdFlag(self: MetalStd) []const u8 {
        return switch (self) {
            .metal3_2 => "-std=metal3.2",
            .metal4_0 => "-std=metal4.0",
        };
    }

    /// The same for every standard: one library holds kernels of both.
    pub fn minOsFlag(_: MetalStd) []const u8 {
        return "-mmacosx-version-min=" ++ MIN_MACOS;
    }

    /// Exact `MTLLanguageVersion` tag registered in the precompiled library table and passed
    /// to runtime `MTLCompileOptions.languageVersion` (no `0` wildcard).
    pub fn langVer(self: MetalStd) u32 {
        return switch (self) {
            .metal3_2 => 0x00030002,
            .metal4_0 => 0x00040000,
        };
    }
};

/// Raw Apple Metal SDK `MTLMathMode` enum values (pinned against `<Metal/Metal.h>` by
/// `_Static_assert` in `packages/quicksilver-core/c/qs_metal.m` and `comptime` checks in `packages/quicksilver-core/backend/metal.zig`).
/// Value `1` (`MTLMathModeRelaxed`) is intentionally omitted.
pub const MetalApiMathMode = enum(u32) {
    safe = 0, // MTLMathModeSafe
    fast = 2, // MTLMathModeFast
};

/// Raw Apple Metal SDK `MTLMathFloatingPointFunctions` enum values (pinned against
/// `<Metal/Metal.h>` by `_Static_assert` in `packages/quicksilver-core/c/qs_metal.m` and `comptime` checks in
/// `packages/quicksilver-core/backend/metal.zig`).
pub const MetalFpFunctions = enum(u32) {
    fast = 0, // MTLMathFloatingPointFunctionsFast
    precise = 1, // MTLMathFloatingPointFunctionsPrecise
};

pub const MACRO_REQUIRE_PRECISE: u32 = 1 << 0;
pub const MACRO_FP_CONTRACT_ON: u32 = 1 << 1;
pub const MACRO_FAST_MATH: u32 = 1 << 2;

pub const Target = enum {
    metal_api,
    metal_cli,
    nvrtc,
    zig_nvptx,
};

pub const SpecError = error{UnsupportedOperation};

pub const Spec = struct {
    mode: MathMode,
    target: Target,
    metal_api_math_mode: ?MetalApiMathMode,
    metal_fp_functions: ?MetalFpFunctions,
    macro_mask: u32,
    metal_math_mode_flag: []const u8,
    metal_fp32_functions_flag: []const u8,
    legacy_math_mode_flag: []const u8,
    fallback_fast_math_flag: []const u8,
    macros: []const []const u8,
    /// Target command-line flags (math flags + macros) for CLI / subprocess compilers.
    cli_flags: []const []const u8,
    /// Sentinel-terminated target flags for C API compilers (e.g. NVRTC).
    c_flags: []const [*:0]const u8,
};

const METAL_PRECISE_MATH_FLAG = "-fmetal-math-mode=safe";
const METAL_PRECISE_FP32_FLAG = "-fmetal-math-fp32-functions=precise";
const METAL_PRECISE_MACROS = [_][]const u8{"-DQS_REQUIRE_PRECISE=1"};

const METAL_MLX_SAFE_MATH_FLAG = "-fmetal-math-mode=safe";
const METAL_MLX_SAFE_FP32_FLAG = "-fmetal-math-fp32-functions=fast";
const METAL_MLX_SAFE_MACROS = [_][]const u8{ "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1" };

const METAL_MLX_STOCK_MATH_FLAG = "-fmetal-math-mode=safe";
const METAL_MLX_STOCK_FP32_FLAG = "-fmetal-math-fp32-functions=precise";
const METAL_MLX_STOCK_MACROS = [_][]const u8{ "-DQS_REQUIRE_PRECISE=1", "-DQS_FP_CONTRACT_ON=1" };

const METAL_FAST_MATH_FLAG = "-fmetal-math-mode=fast";
const METAL_FAST_FP32_FLAG = "-fmetal-math-fp32-functions=fast";
const METAL_FAST_MACROS = [_][]const u8{"-DQS_FAST_MATH=1"};

fn buildMetalCliFlags(
    comptime math_flag: []const u8,
    comptime fp32_flag: []const u8,
    comptime macros: []const []const u8,
) [2 + macros.len][]const u8 {
    var out: [2 + macros.len][]const u8 = undefined;
    out[0] = math_flag;
    out[1] = fp32_flag;
    for (macros, 0..) |m, i| out[2 + i] = m;
    return out;
}

fn cFlagsFromZ(comptime flags: []const [:0]const u8) [flags.len][*:0]const u8 {
    var out: [flags.len][*:0]const u8 = undefined;
    for (flags, 0..) |f, i| out[i] = f.ptr;
    return out;
}

fn cliFlagsFromZ(comptime flags: []const [:0]const u8) [flags.len][]const u8 {
    var out: [flags.len][]const u8 = undefined;
    for (flags, 0..) |f, i| out[i] = f;
    return out;
}

const METAL_CLI_PRECISE_FLAGS = buildMetalCliFlags(METAL_PRECISE_MATH_FLAG, METAL_PRECISE_FP32_FLAG, &METAL_PRECISE_MACROS);
const METAL_CLI_MLX_SAFE_FLAGS = buildMetalCliFlags(METAL_MLX_SAFE_MATH_FLAG, METAL_MLX_SAFE_FP32_FLAG, &METAL_MLX_SAFE_MACROS);
const METAL_CLI_MLX_STOCK_FLAGS = buildMetalCliFlags(METAL_MLX_STOCK_MATH_FLAG, METAL_MLX_STOCK_FP32_FLAG, &METAL_MLX_STOCK_MACROS);
const METAL_CLI_FAST_FLAGS = buildMetalCliFlags(METAL_FAST_MATH_FLAG, METAL_FAST_FP32_FLAG, &METAL_FAST_MACROS);

const NVRTC_PRECISE_FLAGS = [_][:0]const u8{
    "--fmad=false",
    "--prec-div=true",
    "--prec-sqrt=true",
    "--ftz=false",
    "-DQS_REQUIRE_PRECISE=1",
};
const NVRTC_PRECISE_C_FLAGS = cFlagsFromZ(&NVRTC_PRECISE_FLAGS);
const NVRTC_PRECISE_CLI_FLAGS = cliFlagsFromZ(&NVRTC_PRECISE_FLAGS);

const NVRTC_FAST_FLAGS = [_][:0]const u8{
    "--use_fast_math",
    "-DQS_FAST_MATH=1",
};
const NVRTC_FAST_C_FLAGS = cFlagsFromZ(&NVRTC_FAST_FLAGS);
const NVRTC_FAST_CLI_FLAGS = cliFlagsFromZ(&NVRTC_FAST_FLAGS);

const ZIG_NVPTX_PRECISE_FLAGS = [_][:0]const u8{
    "-fno-fast-math",
    "-ffp-contract=off",
    "-fdenormal-fp-math=ieee",
    "-DQS_REQUIRE_PRECISE=1",
};
const ZIG_NVPTX_PRECISE_C_FLAGS = cFlagsFromZ(&ZIG_NVPTX_PRECISE_FLAGS);
const ZIG_NVPTX_PRECISE_CLI_FLAGS = cliFlagsFromZ(&ZIG_NVPTX_PRECISE_FLAGS);

const ZIG_NVPTX_FAST_FLAGS = [_][:0]const u8{
    "-DQS_FAST_MATH=1",
};
const ZIG_NVPTX_FAST_C_FLAGS = cFlagsFromZ(&ZIG_NVPTX_FAST_FLAGS);
const ZIG_NVPTX_FAST_CLI_FLAGS = cliFlagsFromZ(&ZIG_NVPTX_FAST_FLAGS);

/// Returns the single authoritative compile specification for `(mode, target)`.
/// `.mlx_safe` is Metal-only and fails closed with `error.UnsupportedOperation` on non-Metal targets.
pub fn spec(mode: MathMode, target: Target) SpecError!Spec {
    return switch (target) {
        .metal_api, .metal_cli => switch (mode) {
            .precise => .{
                .mode = mode,
                .target = target,
                .metal_api_math_mode = .safe,
                .metal_fp_functions = .precise,
                .macro_mask = MACRO_REQUIRE_PRECISE,
                .metal_math_mode_flag = METAL_PRECISE_MATH_FLAG,
                .metal_fp32_functions_flag = METAL_PRECISE_FP32_FLAG,
                .legacy_math_mode_flag = "-fmath-mode=safe",
                .fallback_fast_math_flag = "-fno-fast-math",
                .macros = &METAL_PRECISE_MACROS,
                .cli_flags = &METAL_CLI_PRECISE_FLAGS,
                .c_flags = &.{},
            },
            .mlx_safe => .{
                .mode = mode,
                .target = target,
                .metal_api_math_mode = .safe,
                .metal_fp_functions = .fast,
                .macro_mask = MACRO_REQUIRE_PRECISE | MACRO_FP_CONTRACT_ON,
                .metal_math_mode_flag = METAL_MLX_SAFE_MATH_FLAG,
                .metal_fp32_functions_flag = METAL_MLX_SAFE_FP32_FLAG,
                .legacy_math_mode_flag = "-fmath-mode=safe",
                .fallback_fast_math_flag = "-fno-fast-math",
                .macros = &METAL_MLX_SAFE_MACROS,
                .cli_flags = &METAL_CLI_MLX_SAFE_FLAGS,
                .c_flags = &.{},
            },
            .mlx_stock => .{
                .mode = mode,
                .target = target,
                .metal_api_math_mode = .safe,
                .metal_fp_functions = .precise,
                .macro_mask = MACRO_REQUIRE_PRECISE | MACRO_FP_CONTRACT_ON,
                .metal_math_mode_flag = METAL_MLX_STOCK_MATH_FLAG,
                .metal_fp32_functions_flag = METAL_MLX_STOCK_FP32_FLAG,
                .legacy_math_mode_flag = "-fmath-mode=safe",
                .fallback_fast_math_flag = "-fno-fast-math",
                .macros = &METAL_MLX_STOCK_MACROS,
                .cli_flags = &METAL_CLI_MLX_STOCK_FLAGS,
                .c_flags = &.{},
            },
            .fast => .{
                .mode = mode,
                .target = target,
                .metal_api_math_mode = .fast,
                .metal_fp_functions = .fast,
                .macro_mask = MACRO_FAST_MATH,
                .metal_math_mode_flag = METAL_FAST_MATH_FLAG,
                .metal_fp32_functions_flag = METAL_FAST_FP32_FLAG,
                .legacy_math_mode_flag = "-fmath-mode=fast",
                .fallback_fast_math_flag = "-ffast-math",
                .macros = &METAL_FAST_MACROS,
                .cli_flags = &METAL_CLI_FAST_FLAGS,
                .c_flags = &.{},
            },
        },
        .nvrtc => switch (mode) {
            .precise => .{
                .mode = mode,
                .target = target,
                .metal_api_math_mode = null,
                .metal_fp_functions = null,
                .macro_mask = MACRO_REQUIRE_PRECISE,
                .metal_math_mode_flag = "",
                .metal_fp32_functions_flag = "",
                .legacy_math_mode_flag = "",
                .fallback_fast_math_flag = "",
                .macros = &METAL_PRECISE_MACROS,
                .cli_flags = &NVRTC_PRECISE_CLI_FLAGS,
                .c_flags = &NVRTC_PRECISE_C_FLAGS,
            },
            .fast => .{
                .mode = mode,
                .target = target,
                .metal_api_math_mode = null,
                .metal_fp_functions = null,
                .macro_mask = MACRO_FAST_MATH,
                .metal_math_mode_flag = "",
                .metal_fp32_functions_flag = "",
                .legacy_math_mode_flag = "",
                .fallback_fast_math_flag = "",
                .macros = &METAL_FAST_MACROS,
                .cli_flags = &NVRTC_FAST_CLI_FLAGS,
                .c_flags = &NVRTC_FAST_C_FLAGS,
            },
            .mlx_safe, .mlx_stock => error.UnsupportedOperation,
        },
        .zig_nvptx => switch (mode) {
            .precise => .{
                .mode = mode,
                .target = target,
                .metal_api_math_mode = null,
                .metal_fp_functions = null,
                .macro_mask = MACRO_REQUIRE_PRECISE,
                .metal_math_mode_flag = "",
                .metal_fp32_functions_flag = "",
                .legacy_math_mode_flag = "",
                .fallback_fast_math_flag = "",
                .macros = &METAL_PRECISE_MACROS,
                .cli_flags = &ZIG_NVPTX_PRECISE_CLI_FLAGS,
                .c_flags = &ZIG_NVPTX_PRECISE_C_FLAGS,
            },
            .fast => .{
                .mode = mode,
                .target = target,
                .metal_api_math_mode = null,
                .metal_fp_functions = null,
                .macro_mask = MACRO_FAST_MATH,
                .metal_math_mode_flag = "",
                .metal_fp32_functions_flag = "",
                .legacy_math_mode_flag = "",
                .fallback_fast_math_flag = "",
                .macros = &METAL_FAST_MACROS,
                .cli_flags = &ZIG_NVPTX_FAST_CLI_FLAGS,
                .c_flags = &ZIG_NVPTX_FAST_C_FLAGS,
            },
            .mlx_safe, .mlx_stock => error.UnsupportedOperation,
        },
    };
}

/// Complete Metal AOT + JIT compile options derived strictly from `spec(mode, .metal_cli)` and `metal_std`.
pub const MetalCompileOptions = struct {
    std_flag: []const u8,
    min_os_flag: []const u8,
    metal_math_mode_flag: []const u8,
    metal_fp32_functions_flag: []const u8,
    legacy_math_mode_flag: []const u8,
    fallback_fast_math_flag: []const u8,
    macros: []const []const u8,
    cli_flags: []const []const u8,
    metal_api_math_mode: MetalApiMathMode,
    metal_fp_functions: MetalFpFunctions,
    macro_mask: u32,
    lang_ver: u32,
};

pub fn metalCompileOptions(mode: MathMode, metal_std: MetalStd) MetalCompileOptions {
    const s = spec(mode, .metal_cli) catch unreachable;
    return .{
        .std_flag = metal_std.stdFlag(),
        .min_os_flag = metal_std.minOsFlag(),
        .metal_math_mode_flag = s.metal_math_mode_flag,
        .metal_fp32_functions_flag = s.metal_fp32_functions_flag,
        .legacy_math_mode_flag = s.legacy_math_mode_flag,
        .fallback_fast_math_flag = s.fallback_fast_math_flag,
        .macros = s.macros,
        .cli_flags = s.cli_flags,
        .metal_api_math_mode = s.metal_api_math_mode.?,
        .metal_fp_functions = s.metal_fp_functions.?,
        .macro_mask = s.macro_mask,
        .lang_ver = metal_std.langVer(),
    };
}

/// Single owner mapping global `MathOrder` to default `MathMode`.
pub fn fromOrder(order: MathOrder) MathMode {
    return switch (order) {
        .fast_lossless => .fast,
        .mlx => .precise,
    };
}

/// Caller domain for pipeline math-mode resolution (`#562` D1 / `#919`):
/// - `native`: direct Quicksilver callers (`quickgroup_ops_host.ops`,`quickllm.llm`, plugins); preserves `main`'s
///   compile mode in every `MathOrder` (`.fast_lossless` and `.mlx`).
/// - `mlx_abi`: `mlx_*` C-ABI exports (`packages/quickmlx/src/mlx.zig`); compiles `.mlx_stock`
///   (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` + FP contraction ON) so
///   Stock MLX 0.33.0 parity holds across chips without changing native callers.
pub const MathCaller = enum(u8) {
    native = 0,
    mlx_abi = 1,
};

/// Single authoritative owner mapping `(MathCaller, MathOrder, fast_native, mlx_native)` to
/// `MathMode` (`#520` / `#562` D1 / `#919`):
/// - `caller == .mlx_abi`: ALWAYS returns `.mlx_stock` (independent of process `MathOrder`).
/// - `caller == .native`: returns `mlx_native` when `order == .mlx`, else `fast_native`.
pub inline fn resolveMode(
    caller: MathCaller,
    order: MathOrder,
    fast_native: MathMode,
    mlx_native: MathMode,
) MathMode {
    return switch (caller) {
        .mlx_abi => .mlx_stock,
        .native => if (order == .mlx) mlx_native else fast_native,
    };
}

/// Single-owner resolver for units that compile in their declared `primary` mode under
/// `MathCaller.native` (both `.fast_lossless` and `.mlx`, `#520` D5 / MM-2b) and in
/// `.mlx_stock` under `MathCaller.mlx_abi` (`#562` D1 / `#919`).
pub inline fn resolvePrimaryMode(
    caller: MathCaller,
    primary: MathMode,
) MathMode {
    return resolveMode(caller, .fast_lossless, primary, primary);
}

/// Single-owner order-to-mode resolver for sites whose `.fast_lossless` native mode follows
/// `fromOrder(.fast_lossless)` while `.mlx` native mode uses an explicit per-unit mode
/// (e.g. `metal_units.primaryMode(...)`). Under `MathCaller.mlx_abi`, always `.mlx_stock` (`#520` MM-2a).
pub inline fn resolveOrderMode(
    caller: MathCaller,
    order: MathOrder,
    mlx_native: MathMode,
) MathMode {
    return resolveMode(caller, order, fromOrder(.fast_lossless), mlx_native);
}

/// Single-owner order-to-mode resolver for sites whose native modes follow `fromOrder(order)`
/// directly (`.fast_lossless` -> `.fast`, `.mlx` -> `.precise`), while `MathCaller.mlx_abi`
/// compiles `.mlx_stock` (`#520` MM-2a).
pub inline fn resolveFromOrder(
    caller: MathCaller,
    order: MathOrder,
) MathMode {
    return resolveMode(caller, order, fromOrder(.fast_lossless), fromOrder(.mlx));
}

/// Single table mapping each `KernelGroup` to its D4 bespoke reference `MathMode` override:
///   - `.qwen4`, `.nax_int8`, `.attn`, `.mlx_abi` -> `.mlx_safe` (matches Stock MLX `MTLMathModeSafe` + FP contraction ON).
///   - `.attn_precise`, `.native_precise` -> `.precise` (no FP contraction; preserves exact bits).
///   - `.smoke`, `.nax_bf16` -> `null` (follows global `fromOrder(order)` mapping).
pub fn groupMathMode(group: KernelGroup) ?MathMode {
    return switch (group) {
        .qwen4, .nax_int8, .attn, .mlx_abi => .mlx_safe,
        .attn_precise, .native_precise => .precise,
        .smoke, .nax_bf16 => null,
    };
}

/// Single owner of fusion compile `MathMode` for a graph matrix entry:
///   - Per-group D4 bespoke reference mode (`groupMathMode(group)`) applies when non-null.
///   - Otherwise maps global `MathOrder` via `fromOrder(order)`.
pub fn pipelineMathMode(order: MathOrder, group: KernelGroup) MathMode {
    if (groupMathMode(group)) |gm| return gm;
    return fromOrder(order);
}

// ── T1 Unit Tests ────────────────────────────────────────────────────────────

test "math_mode T1: MathMode omits relaxed and rejects reserved integer 2" {
    try std.testing.expectEqual(@as(usize, 4), @typeInfo(MathMode).@"enum".field_names.len);
    try std.testing.expectEqual(@as(c_int, 0), @intFromEnum(MathMode.fast));
    try std.testing.expectEqual(@as(c_int, 1), @intFromEnum(MathMode.precise));
    try std.testing.expectEqual(@as(c_int, 3), @intFromEnum(MathMode.mlx_safe));
    try std.testing.expectEqual(@as(c_int, 4), @intFromEnum(MathMode.mlx_stock));
    try std.testing.expectEqual(@as(?MathMode, .fast), MathMode.fromInt(0));
    try std.testing.expectEqual(@as(?MathMode, .precise), MathMode.fromInt(1));
    try std.testing.expectEqual(@as(?MathMode, null), MathMode.fromInt(2));
    try std.testing.expectEqual(@as(?MathMode, .mlx_safe), MathMode.fromInt(3));
    try std.testing.expectEqual(@as(?MathMode, .mlx_stock), MathMode.fromInt(4));
    try std.testing.expectEqual(@as(?MathMode, null), MathMode.fromInt(-1));
    try std.testing.expectEqual(@as(?MathMode, null), MathMode.fromInt(5));

    try std.testing.expect(!MathMode.fast.isMetalOnly());
    try std.testing.expect(!MathMode.precise.isMetalOnly());
    try std.testing.expect(MathMode.mlx_safe.isMetalOnly());
    try std.testing.expect(MathMode.mlx_stock.isMetalOnly());
    try std.testing.expect(!MathMode.fast.forbidsPrebuilt());
    try std.testing.expect(MathMode.precise.forbidsPrebuilt());
    try std.testing.expect(MathMode.mlx_safe.forbidsPrebuilt());
    try std.testing.expect(MathMode.mlx_stock.forbidsPrebuilt());
}

test "math_mode T1: MetalStd.langVer returns exact non-zero MTLLanguageVersion constants" {
    try std.testing.expectEqual(@as(u32, 0x00030002), MetalStd.metal3_2.langVer());
    try std.testing.expectEqual(@as(u32, 0x00040000), MetalStd.metal4_0.langVer());
    try std.testing.expect(MetalStd.metal3_2.langVer() != 0);
    try std.testing.expect(MetalStd.metal4_0.langVer() != 0);
    try std.testing.expectEqualStrings("-std=metal3.2", MetalStd.metal3_2.stdFlag());
    try std.testing.expectEqualStrings("-std=metal4.0", MetalStd.metal4_0.stdFlag());
}

test "math_mode: every Metal standard and math mode is compiled for MIN_MACOS" {
    for (std.enums.values(MetalStd)) |metal_std| {
        for (std.enums.values(MathMode)) |mode| {
            try std.testing.expectEqualStrings("-mmacosx-version-min=27.0", metalCompileOptions(mode, metal_std).min_os_flag);
        }
    }
}

test "math_mode T1: spec covers every (mode, target) pair and fails closed on non-Metal mlx_safe" {
    // Metal specs: assert every field AND exact single-owner parity between flag fields + macros and cli_flags.
    const m_prec = try spec(.precise, .metal_api);
    try std.testing.expectEqual(MetalApiMathMode.safe, m_prec.metal_api_math_mode.?);
    try std.testing.expectEqual(MetalFpFunctions.precise, m_prec.metal_fp_functions.?);
    try std.testing.expectEqual(MACRO_REQUIRE_PRECISE, m_prec.macro_mask);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", m_prec.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", m_prec.metal_fp32_functions_flag);
    try std.testing.expectEqual(@as(usize, 3), m_prec.cli_flags.len);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", m_prec.cli_flags[0]);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", m_prec.cli_flags[1]);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", m_prec.cli_flags[2]);

    const m_mlx = try spec(.mlx_safe, .metal_cli);
    try std.testing.expectEqual(MetalApiMathMode.safe, m_mlx.metal_api_math_mode.?);
    try std.testing.expectEqual(MetalFpFunctions.fast, m_mlx.metal_fp_functions.?);
    try std.testing.expectEqual(MACRO_REQUIRE_PRECISE | MACRO_FP_CONTRACT_ON, m_mlx.macro_mask);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", m_mlx.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", m_mlx.metal_fp32_functions_flag);
    try std.testing.expectEqual(@as(usize, 4), m_mlx.cli_flags.len);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", m_mlx.cli_flags[0]);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", m_mlx.cli_flags[1]);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", m_mlx.cli_flags[2]);
    try std.testing.expectEqualStrings("-DQS_FP_CONTRACT_ON=1", m_mlx.cli_flags[3]);

    const m_stock = try spec(.mlx_stock, .metal_cli);
    try std.testing.expectEqual(MetalApiMathMode.safe, m_stock.metal_api_math_mode.?);
    try std.testing.expectEqual(MetalFpFunctions.precise, m_stock.metal_fp_functions.?);
    try std.testing.expectEqual(MACRO_REQUIRE_PRECISE | MACRO_FP_CONTRACT_ON, m_stock.macro_mask);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", m_stock.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", m_stock.metal_fp32_functions_flag);
    try std.testing.expectEqual(@as(usize, 4), m_stock.cli_flags.len);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", m_stock.cli_flags[0]);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", m_stock.cli_flags[1]);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", m_stock.cli_flags[2]);
    try std.testing.expectEqualStrings("-DQS_FP_CONTRACT_ON=1", m_stock.cli_flags[3]);

    const m_fast = try spec(.fast, .metal_api);
    try std.testing.expectEqual(MetalApiMathMode.fast, m_fast.metal_api_math_mode.?);
    try std.testing.expectEqual(MetalFpFunctions.fast, m_fast.metal_fp_functions.?);
    try std.testing.expectEqual(MACRO_FAST_MATH, m_fast.macro_mask);
    try std.testing.expectEqualStrings("-fmetal-math-mode=fast", m_fast.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", m_fast.metal_fp32_functions_flag);
    try std.testing.expectEqual(@as(usize, 3), m_fast.cli_flags.len);
    try std.testing.expectEqualStrings("-fmetal-math-mode=fast", m_fast.cli_flags[0]);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", m_fast.cli_flags[1]);
    try std.testing.expectEqualStrings("-DQS_FAST_MATH=1", m_fast.cli_flags[2]);

    for ([_]MathMode{ .precise, .mlx_safe, .mlx_stock, .fast }) |mode| {
        const s = try spec(mode, .metal_cli);
        try std.testing.expectEqual(2 + s.macros.len, s.cli_flags.len);
        try std.testing.expectEqualStrings(s.metal_math_mode_flag, s.cli_flags[0]);
        try std.testing.expectEqualStrings(s.metal_fp32_functions_flag, s.cli_flags[1]);
        for (s.macros, 0..) |m, i| {
            try std.testing.expectEqualStrings(m, s.cli_flags[2 + i]);
        }
    }

    // NVRTC specs: assert every element and c_flags <-> cli_flags equality.
    const nv_prec = try spec(.precise, .nvrtc);
    try std.testing.expectEqual(@as(usize, 5), nv_prec.c_flags.len);
    try std.testing.expectEqual(@as(usize, 5), nv_prec.cli_flags.len);
    const want_nv_prec = [_][]const u8{
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "--ftz=false",
        "-DQS_REQUIRE_PRECISE=1",
    };
    for (want_nv_prec, 0..) |w, i| {
        try std.testing.expectEqualStrings(w, std.mem.span(nv_prec.c_flags[i]));
        try std.testing.expectEqualStrings(w, nv_prec.cli_flags[i]);
    }

    const nv_fast = try spec(.fast, .nvrtc);
    try std.testing.expectEqual(@as(usize, 2), nv_fast.c_flags.len);
    try std.testing.expectEqual(@as(usize, 2), nv_fast.cli_flags.len);
    const want_nv_fast = [_][]const u8{ "--use_fast_math", "-DQS_FAST_MATH=1" };
    for (want_nv_fast, 0..) |w, i| {
        try std.testing.expectEqualStrings(w, std.mem.span(nv_fast.c_flags[i]));
        try std.testing.expectEqualStrings(w, nv_fast.cli_flags[i]);
    }
    try std.testing.expectError(SpecError.UnsupportedOperation, spec(.mlx_safe, .nvrtc));
    try std.testing.expectError(SpecError.UnsupportedOperation, spec(.mlx_stock, .nvrtc));

    // zig_nvptx specs: assert every element and c_flags <-> cli_flags equality.
    const znv_prec = try spec(.precise, .zig_nvptx);
    try std.testing.expectEqual(@as(usize, 4), znv_prec.cli_flags.len);
    try std.testing.expectEqual(@as(usize, 4), znv_prec.c_flags.len);
    const want_znv_prec = [_][]const u8{
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fdenormal-fp-math=ieee",
        "-DQS_REQUIRE_PRECISE=1",
    };
    for (want_znv_prec, 0..) |w, i| {
        try std.testing.expectEqualStrings(w, znv_prec.cli_flags[i]);
        try std.testing.expectEqualStrings(w, std.mem.span(znv_prec.c_flags[i]));
    }

    const znv_fast = try spec(.fast, .zig_nvptx);
    try std.testing.expectEqual(@as(usize, 1), znv_fast.cli_flags.len);
    try std.testing.expectEqual(@as(usize, 1), znv_fast.c_flags.len);
    try std.testing.expectEqualStrings("-DQS_FAST_MATH=1", znv_fast.cli_flags[0]);
    try std.testing.expectEqualStrings("-DQS_FAST_MATH=1", std.mem.span(znv_fast.c_flags[0]));
    try std.testing.expectError(SpecError.UnsupportedOperation, spec(.mlx_safe, .zig_nvptx));
    try std.testing.expectError(SpecError.UnsupportedOperation, spec(.mlx_stock, .zig_nvptx));
}

test "math_mode T1: fromOrder, resolveMode, groupMathMode, and pipelineMathMode" {
    try std.testing.expectEqual(MathMode.fast, fromOrder(.fast_lossless));
    try std.testing.expectEqual(MathMode.precise, fromOrder(.mlx));

    for ([_]MathMode{ .fast, .precise, .mlx_safe }) |fast_m| {
        for ([_]MathMode{ .precise, .mlx_safe }) |mlx_m| {
            try std.testing.expectEqual(fast_m, resolveMode(.native, .fast_lossless, fast_m, mlx_m));
            try std.testing.expectEqual(mlx_m, resolveMode(.native, .mlx, fast_m, mlx_m));
            try std.testing.expectEqual(MathMode.mlx_stock, resolveMode(.mlx_abi, .fast_lossless, fast_m, mlx_m));
            try std.testing.expectEqual(MathMode.mlx_stock, resolveMode(.mlx_abi, .mlx, fast_m, mlx_m));
        }
    }

    try std.testing.expectEqual(fromOrder(.fast_lossless), resolveFromOrder(.native, .fast_lossless));
    try std.testing.expectEqual(fromOrder(.mlx), resolveFromOrder(.native, .mlx));
    try std.testing.expectEqual(MathMode.mlx_stock, resolveFromOrder(.mlx_abi, .fast_lossless));
    try std.testing.expectEqual(MathMode.mlx_stock, resolveFromOrder(.mlx_abi, .mlx));
    for ([_]MathMode{ .precise, .mlx_safe }) |mlx_m| {
        try std.testing.expectEqual(mlx_m, resolvePrimaryMode(.native, mlx_m));
        try std.testing.expectEqual(MathMode.mlx_stock, resolvePrimaryMode(.mlx_abi, mlx_m));
        try std.testing.expectEqual(fromOrder(.fast_lossless), resolveOrderMode(.native, .fast_lossless, mlx_m));
        try std.testing.expectEqual(mlx_m, resolveOrderMode(.native, .mlx, mlx_m));
        try std.testing.expectEqual(MathMode.mlx_stock, resolveOrderMode(.mlx_abi, .fast_lossless, mlx_m));
        try std.testing.expectEqual(MathMode.mlx_stock, resolveOrderMode(.mlx_abi, .mlx, mlx_m));
    }

    try std.testing.expectEqual(@as(?MathMode, .mlx_safe), groupMathMode(.qwen4));
    try std.testing.expectEqual(@as(?MathMode, .mlx_safe), groupMathMode(.nax_int8));
    try std.testing.expectEqual(@as(?MathMode, .mlx_safe), groupMathMode(.attn));
    try std.testing.expectEqual(@as(?MathMode, .precise), groupMathMode(.attn_precise));
    try std.testing.expectEqual(@as(?MathMode, .mlx_safe), groupMathMode(.mlx_abi));
    try std.testing.expectEqual(MathMode.mlx_safe, pipelineMathMode(.mlx, .mlx_abi));
    try std.testing.expectEqual(@as(?MathMode, null), groupMathMode(.smoke));
    try std.testing.expectEqual(@as(?MathMode, null), groupMathMode(.nax_bf16));

    try std.testing.expectEqual(MathMode.mlx_safe, pipelineMathMode(.fast_lossless, .qwen4));
    try std.testing.expectEqual(MathMode.mlx_safe, pipelineMathMode(.mlx, .qwen4));
    try std.testing.expectEqual(MathMode.mlx_safe, pipelineMathMode(.fast_lossless, .nax_int8));
    try std.testing.expectEqual(MathMode.mlx_safe, pipelineMathMode(.mlx, .nax_int8));
    try std.testing.expectEqual(MathMode.mlx_safe, pipelineMathMode(.fast_lossless, .attn));
    try std.testing.expectEqual(MathMode.mlx_safe, pipelineMathMode(.mlx, .attn));
    try std.testing.expectEqual(MathMode.precise, pipelineMathMode(.fast_lossless, .attn_precise));
    try std.testing.expectEqual(MathMode.precise, pipelineMathMode(.mlx, .attn_precise));
    try std.testing.expectEqual(MathMode.fast, pipelineMathMode(.fast_lossless, .smoke));
    try std.testing.expectEqual(MathMode.precise, pipelineMathMode(.mlx, .smoke));
    try std.testing.expectEqual(MathMode.fast, pipelineMathMode(.fast_lossless, .nax_bf16));
    try std.testing.expectEqual(MathMode.precise, pipelineMathMode(.mlx, .nax_bf16));
}
