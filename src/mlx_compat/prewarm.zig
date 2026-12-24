// SPDX-License-Identifier: Apache-2.0
//! Bounded, non-blocking background pre-warm for first-request Metal latency (`#1477`).
//!
//! Driven strictly from the build-generated `metal_units.prewarm_units` manifest (declared in
//! `packages/groups/**/*.unit`, validated by `scripts/metal_flatten.zig`, and mirrored into
//! `precompiled_metallibs.zig` by `scripts/qs_aot.zig`).
//!
//! Design invariants:
//! - Never runs in CPU-only CLI tools or library-only processes (triggered lazily on the first
//!   real Metal GPU command-buffer commit on `ActiveStream`, never at runtime creation or CPU ops).
//! - Opt-out via `QS_NO_PREWARM=1` (`qsenv` single owner -> `Device.env.no_prewarm`).
//! - Production auto-prewarm only launches when `precompiled_metallibs.precompile_enabled` is true
//!   so `-Dprecompile-metal=false` builds never trigger background Clang MSL JIT.
//! - Runs on one detached `QOS_CLASS_UTILITY` worker thread; checks generation cancellation before
//!   every item and pauses outside any `RuntimeLease` whenever `PipelineCache.foregroundCompilingCount() > 0`.
//!   Any overlap with a foreground request arriving mid-item is bounded to at most the single
//!   in-flight PSO compile inside `MTLCompilerService`.
//! - Never holds `PipelineCache.mu` or `g_lib_cache_mu` across Metal library open / PSO creation.

const std = @import("std");
const builtin = @import("builtin");
const metal_units = @import("metal_units");
const precompiled_metallibs = @import("precompiled_metallibs");
const root = @import("../root.zig");

const QOS_CLASS_UTILITY: c_uint = 0x11;

const darwin_qos = if (builtin.os.tag == .macos) struct {
    extern "c" fn pthread_set_qos_class_self_np(qos_class: c_uint, relative_priority: c_int) c_int;
} else struct {};

pub const PrewarmItem = struct {
    unit_id: metal_units.UnitId,
    source: []const u8,
    fn_name: [:0]const u8,
    math_mode: root.MathMode,
    metal_std: metal_units.MetalStd,
    fc: root.FnConstants,
    /// When true, only pre-warmed on non-NAX devices (e.g. non-NAX `steel_attention`).
    non_nax_only: bool = false,
    /// When > 0, `resolveItemForArch` populates SDPA 2-pass `blocks` (FC 26) from
    /// `mlx_sdpa_stock.prewarmVector2Pass1Fc(arch_char, sdpa_2pass_gqa)` for this GQA ratio.
    sdpa_2pass_gqa: u32 = 0,
};

pub const CompileItemResult = enum {
    ok,
    failed,
    stop,
};

pub const CompileItemFn = *const fn (target_ctx_id: u64, item: *const PrewarmItem) CompileItemResult;

/// Representative decode shapes used to pick device-matched SDPA 2-pass `blocks` (FC 26):
/// single-token decode at 4K KV length (uses `vector2Pass1Name` on every Apple Silicon tier,
/// covering both `gqa=4` -> `blocks=64` and `gqa=8` -> `blocks=128` on Max `'s'`).
pub const SDPA_2PASS_PREWARM_GQA: u32 = root.mlx_sdpa_stock.PREWARM_2PASS_GQA;
pub const SDPA_2PASS_PREWARM_GQA_WIDE: u32 = root.mlx_sdpa_stock.PREWARM_2PASS_GQA_WIDE;
pub const SDPA_2PASS_PREWARM_QL: u32 = root.mlx_sdpa_stock.PREWARM_2PASS_QL;
pub const SDPA_2PASS_PREWARM_KL: u32 = root.mlx_sdpa_stock.PREWARM_2PASS_KL;

fn ropeFc(single: bool) root.FnConstants {
    var fc: root.FnConstants = .{};
    fc.putBool(1, true) catch unreachable; // forward = true
    fc.putBool(2, false) catch unreachable; // traditional = false
    if (!single) fc.putBool(3, false) catch unreachable; // hs_transpose = false
    return fc;
}

fn steelAttnCausalFc() root.FnConstants {
    return root.mlx_sdpa_stock.buildFullFc(true, true, false, true, false, false, -1);
}

pub fn sdpaVector2Pass1FcForArch(arch_char: u8, gqa: u32) root.FnConstants {
    return root.mlx_sdpa_stock.prewarmVector2Pass1Fc(arch_char, gqa);
}

fn sdpaVector2Pass1Fc(gqa: u32) root.FnConstants {
    // Fallback default ('g' base/Pro tier); overridden per device by `resolveItemForDevice`.
    return sdpaVector2Pass1FcForArch('g', gqa);
}

fn gatherQmmRhsFc() root.FnConstants {
    var fc: root.FnConstants = .{};
    fc.putBool(201, true) catch unreachable; // align_N
    fc.putBool(202, true) catch unreachable; // align_K
    return fc;
}

fn steelGemmFusedFc() root.FnConstants {
    var fc: root.FnConstants = .{};
    fc.putBool(10, false) catch unreachable; // has_batch
    fc.putBool(100, false) catch unreachable; // use_out_source
    fc.putBool(110, false) catch unreachable; // do_axpby
    fc.putBool(200, true) catch unreachable; // align_M
    fc.putBool(201, true) catch unreachable; // align_N
    fc.putBool(202, true) catch unreachable; // align_K
    return fc;
}

fn steelGemmSplitKFc() root.FnConstants {
    var fc: root.FnConstants = .{};
    fc.putBool(200, true) catch unreachable; // align_M
    fc.putBool(201, true) catch unreachable; // align_N
    return fc;
}

const UnitProbe = struct {
    fn_name: [:0]const u8,
    fc: root.FnConstants = .none,
    non_nax_only: bool = false,
    sdpa_2pass_gqa: u32 = 0,
};

/// Single authoritative kernel probe for every unit declared `prewarm = ...` in its `.unit` sidecar.
/// Evaluated at comptime over `metal_units.prewarm_units` so adding a new `prewarm` unit without
/// mapping its representative kernel fails compilation immediately (zero drift).
fn probeForPrewarmUnit(comptime id: metal_units.UnitId) UnitProbe {
    return switch (id) {
        .kg_ops_rope_mlx => .{
            .fn_name = "rope_freqs_float16",
            .fc = ropeFc(false),
        },
        .kg_ops_rms_norm_mlx => .{
            .fn_name = "rmsfloat16",
        },
        .kg_ops_mlx_all_reduce => .{
            .fn_name = "all_reduce_sumfloat16",
        },
        .kg_ops_mlx_all_binary => .{
            .fn_name = "vvn_Addfloat16",
        },
        .kg_ops_mlx_all_unary => .{
            .fn_name = "v_Sigmoidfloat16float16",
        },
        .kg_ops_mlx_copy => .{
            .fn_name = "g1_copyfloat16float16",
        },
        .kg_ops_mlx_all_quantized_nax => .{
            // `stock_route` selects `kg_ops_mlx_all_quantized_nax` only when `batched or bits == 1`,
            // and picks the staged `wm_4_wn_1` kernel for aligned `N % 64 == 0`, `x_offset % 8 == 0`.
            .fn_name = "affine_qmm_t_nax_float16_t_gs_64_b_4_hgs_0_alN_1_batch_1_bm_64_bn_64_wm_4_wn_1",
        },
        .kg_ops_mlx_all_quantized => .{
            // `stock_route` selects `kg_ops_mlx_all_quantized` only when `batched or bits == 1`.
            .fn_name = "affine_qmv_fast_float16_t_gs_64_b_4_hgs_0_batch_1_pr_0_r_4",
        },
        .kg_ops_mlx_all_fp_quantized_nax => .{
            .fn_name = "mxfp4_gather_qmm_rhs_nax_bfloat16_t_gs_32_b_4_hgs_0_t_1_bm_32_bn_64",
            .fc = gatherQmmRhsFc(),
        },
        .kg_ops_mlx_all_fp_quantized => .{
            .fn_name = "mxfp4_gather_qmv_fast_bfloat16_t_gs_32_b_4_hgs_0",
        },
        .kg_ops_mlx_steel_attention_nax => .{
            // No-mask causal uses `_mask<dtype>` (`mlx_sdpa_stock.fullNaxName(..., bool_mask=false)`).
            .fn_name = root.mlx_sdpa_stock.fullNaxName(.float16, 128, 128, false) catch unreachable,
            .fc = steelAttnCausalFc(),
        },
        .kg_ops_mlx_steel_attention => .{
            .fn_name = root.mlx_sdpa_stock.fullSteelName(.float16, 16, 128, 128, false) catch unreachable,
            .fc = steelAttnCausalFc(),
            .non_nax_only = true,
        },
        .kg_ops_mlx_scaled_dot_product_attention => .{
            .fn_name = root.mlx_sdpa_stock.vector2Pass1Name(.float16, 128, 128) catch unreachable,
            .fc = sdpaVector2Pass1Fc(SDPA_2PASS_PREWARM_GQA),
            .sdpa_2pass_gqa = SDPA_2PASS_PREWARM_GQA,
        },
        .kg_ops_arg_reduce_mlx => .{
            .fn_name = "argmax_float16",
        },
        .kg_ops_mlx_logsumexp => .{
            .fn_name = "block_logsumexp_float16",
        },
        .kg_ops_softmax_mlx => .{
            .fn_name = "block_softmax_precise_float16",
        },
        .kg_ops_mlx_indexing_gather_front => .{
            .fn_name = "gather_frontfloat16_uint32_int_1",
        },
        .kg_ops_mlx_indexing_gather_axis => .{
            .fn_name = "gather_axisfloat16uint32_intcc",
        },
        .kg_ops_mlx_compiled_act => .{
            .fn_name = "vv_FusedSwiglufloat16",
        },
        .kg_ops_mlx_compiled_extra => .{
            .fn_name = "vv_FusedSwigluOaibfloat16",
        },
        .kg_ops_steel_gemm_f16_nax => .{
            .fn_name = "steel_gemm_fused_nax_nt_float16_float16_bm64_bn128_bk256_wm2_wn4",
            .fc = steelGemmFusedFc(),
        },
        .kg_ops_steel_gemm_bf16_nax => .{
            .fn_name = "steel_gemm_fused_nax_nt_bfloat16_bfloat16_bm64_bn128_bk256_wm2_wn4",
            .fc = steelGemmFusedFc(),
        },
        .kg_ops_steel_gemm_splitk_f16_nax => .{
            .fn_name = "steel_gemm_splitk_nax_nt_float16_float32_bm64_bn64_bk256_wm2_wn2",
            .fc = steelGemmSplitKFc(),
        },
        .kg_ops_steel_gemm_splitk_bf16_nax => .{
            .fn_name = "steel_gemm_splitk_nax_nt_bfloat16_float32_bm64_bn64_bk256_wm2_wn2",
            .fc = steelGemmSplitKFc(),
        },
        else => @compileError("prewarm: unmapped build-generated prewarm unit '" ++ @tagName(id) ++ "'; add it to probeForPrewarmUnit"),
    };
}

const ExtraPsoSpec = struct {
    id: metal_units.UnitId,
    mode: root.MathMode,
    fn_name: [:0]const u8,
    fc: root.FnConstants = .none,
    non_nax_only: bool = false,
    sdpa_2pass_gqa: u32 = 0,
};

/// Extra high-frequency LLM PSOs built from units already opened in Phase 1, moving cold-cache
/// AIR->AGX specialization off Request 1 (`#1477`). Every entry's `(id, mode)` is verified at
/// comptime to belong to `metal_units.prewarm_units`.
const EXTRA_HOT_PSOS = [_]ExtraPsoSpec{
    .{ .id = .kg_ops_rope_mlx, .mode = .mlx_stock, .fn_name = "rope_float16", .fc = ropeFc(false) },
    .{ .id = .kg_ops_rope_mlx, .mode = .mlx_stock, .fn_name = "rope_bfloat16", .fc = ropeFc(false) },
    .{ .id = .kg_ops_rope_mlx, .mode = .mlx_stock, .fn_name = "rope_single_float16", .fc = ropeFc(true) },
    .{ .id = .kg_ops_rope_mlx, .mode = .mlx_stock, .fn_name = "rope_single_bfloat16", .fc = ropeFc(true) },
    .{ .id = .kg_ops_rms_norm_mlx, .mode = .mlx_stock, .fn_name = "rmsbfloat16" },
    .{ .id = .kg_ops_mlx_steel_attention_nax, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.fullNaxName(.bfloat16, 128, 128, false) catch unreachable, .fc = steelAttnCausalFc() },
    .{ .id = .kg_ops_mlx_steel_attention_nax, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.fullNaxName(.float16, 64, 64, false) catch unreachable, .fc = steelAttnCausalFc() },
    .{ .id = .kg_ops_mlx_steel_attention_nax, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.fullNaxName(.bfloat16, 64, 64, false) catch unreachable, .fc = steelAttnCausalFc() },
    .{ .id = .kg_ops_mlx_scaled_dot_product_attention, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.vector2Pass1Name(.bfloat16, 128, 128) catch unreachable, .fc = sdpaVector2Pass1Fc(SDPA_2PASS_PREWARM_GQA), .sdpa_2pass_gqa = SDPA_2PASS_PREWARM_GQA },
    .{ .id = .kg_ops_mlx_scaled_dot_product_attention, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.vector2Pass1Name(.float16, 64, 64) catch unreachable, .fc = sdpaVector2Pass1Fc(SDPA_2PASS_PREWARM_GQA), .sdpa_2pass_gqa = SDPA_2PASS_PREWARM_GQA },
    .{ .id = .kg_ops_mlx_scaled_dot_product_attention, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.vector2Pass1Name(.bfloat16, 64, 64) catch unreachable, .fc = sdpaVector2Pass1Fc(SDPA_2PASS_PREWARM_GQA), .sdpa_2pass_gqa = SDPA_2PASS_PREWARM_GQA },
    // Wide GQA (`gqa=8`, e.g. 16 Q / 2 KV heads) selects `blocks=128` on Max `'s'` at 4K decode
    // (same key as `gqa=4` on every other tier, so a harmless PipelineCache hit there).
    .{ .id = .kg_ops_mlx_scaled_dot_product_attention, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.vector2Pass1Name(.float16, 128, 128) catch unreachable, .fc = sdpaVector2Pass1Fc(SDPA_2PASS_PREWARM_GQA_WIDE), .sdpa_2pass_gqa = SDPA_2PASS_PREWARM_GQA_WIDE },
    .{ .id = .kg_ops_mlx_scaled_dot_product_attention, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.vector2Pass1Name(.bfloat16, 128, 128) catch unreachable, .fc = sdpaVector2Pass1Fc(SDPA_2PASS_PREWARM_GQA_WIDE), .sdpa_2pass_gqa = SDPA_2PASS_PREWARM_GQA_WIDE },
    .{ .id = .kg_ops_mlx_scaled_dot_product_attention, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.vector2Pass1Name(.float16, 64, 64) catch unreachable, .fc = sdpaVector2Pass1Fc(SDPA_2PASS_PREWARM_GQA_WIDE), .sdpa_2pass_gqa = SDPA_2PASS_PREWARM_GQA_WIDE },
    .{ .id = .kg_ops_mlx_scaled_dot_product_attention, .mode = .mlx_stock, .fn_name = root.mlx_sdpa_stock.vector2Pass1Name(.bfloat16, 64, 64) catch unreachable, .fc = sdpaVector2Pass1Fc(SDPA_2PASS_PREWARM_GQA_WIDE), .sdpa_2pass_gqa = SDPA_2PASS_PREWARM_GQA_WIDE },
    .{ .id = .kg_ops_mlx_all_quantized_nax, .mode = .mlx_stock, .fn_name = "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_1_bm_64_bn_64_wm_4_wn_1" },
    .{ .id = .kg_ops_mlx_all_quantized, .mode = .mlx_stock, .fn_name = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_1_pr_0_r_4" },
};

fn itemFromUnitEntry(comptime entry: metal_units.PrewarmEntry) PrewarmItem {
    const u = comptime metal_units.get(entry.id);
    const probe = comptime probeForPrewarmUnit(entry.id);
    return .{
        .unit_id = entry.id,
        .source = u.source,
        .fn_name = probe.fn_name,
        .math_mode = entry.mode,
        .metal_std = entry.metal_std,
        .fc = probe.fc,
        .non_nax_only = probe.non_nax_only,
        .sdpa_2pass_gqa = probe.sdpa_2pass_gqa,
    };
}

/// Complete ordered pre-warm schedule derived at comptime from `metal_units.prewarm_units`:
/// 1. `kg_ops_rope_mlx` (`rope_freqs_float16`) first so the 13 ms `MTLCompilerService` XPC
///    connect wakes up immediately on the background thread.
/// 2. Every remaining build-generated entry from `metal_units.prewarm_units` (opens each
///    hot embedded `.metallib` zero-copy into `g_precompiled_data_cache` / `g_lib_cache` and
///    builds one representative hot PSO).
/// 3. `EXTRA_HOT_PSOS` (remaining common specialized LLM PSOs from already-open libraries).
pub const SCHEDULE: [metal_units.prewarm_units.len + EXTRA_HOT_PSOS.len]PrewarmItem = blk: {
    @setEvalBranchQuota(2_000_000);
    var items: [metal_units.prewarm_units.len + EXTRA_HOT_PSOS.len]PrewarmItem = undefined;
    var n: usize = 0;

    // 1. Place `kg_ops_rope_mlx` first for immediate XPC wakeup.
    var found_rope = false;
    for (metal_units.prewarm_units) |entry| {
        if (entry.id == .kg_ops_rope_mlx) {
            items[n] = itemFromUnitEntry(entry);
            n += 1;
            found_rope = true;
        }
    }
    if (!found_rope) @compileError("prewarm: kg_ops_rope_mlx must be marked prewarm in its .unit sidecar");

    // 2. Remaining build-generated prewarm units.
    for (metal_units.prewarm_units) |entry| {
        if (entry.id == .kg_ops_rope_mlx) continue;
        items[n] = itemFromUnitEntry(entry);
        n += 1;
    }

    // 3. Extra hot specialized PSOs, verifying every one belongs to `metal_units.prewarm_units`.
    for (EXTRA_HOT_PSOS) |spec| {
        var in_manifest = false;
        for (metal_units.prewarm_units) |entry| {
            if (entry.id == spec.id and entry.mode == spec.mode) {
                in_manifest = true;
                break;
            }
        }
        if (!in_manifest) {
            @compileError("prewarm: EXTRA_HOT_PSOS entry '" ++ @tagName(spec.id) ++ "' is not declared in metal_units.prewarm_units");
        }
        const u = metal_units.get(spec.id);
        items[n] = .{
            .unit_id = spec.id,
            .source = u.source,
            .fn_name = spec.fn_name,
            .math_mode = spec.mode,
            .metal_std = u.metal_std,
            .fc = spec.fc,
            .non_nax_only = spec.non_nax_only,
            .sdpa_2pass_gqa = spec.sdpa_2pass_gqa,
        };
        n += 1;
    }
    if (n != items.len) @compileError("prewarm: SCHEDULE length mismatch");
    break :blk items;
};

pub fn itemEligibleForDevice(item: PrewarmItem, supports_nax: bool) bool {
    if (item.metal_std == .metal4_0 and !supports_nax) return false;
    if (item.non_nax_only and supports_nax) return false;
    return true;
}

/// Resolve device-dependent function constants (such as SDPA 2-pass `blocks` FC 26)
/// for the given Apple Silicon architecture tier char (`'g'`, `'c'`, `'s'`, `'d'`, `'p'`, `'l'`).
pub fn resolveItemForArch(item: PrewarmItem, arch_char: u8) PrewarmItem {
    var out = item;
    if (out.sdpa_2pass_gqa > 0) {
        out.fc = sdpaVector2Pass1FcForArch(arch_char, out.sdpa_2pass_gqa);
    }
    return out;
}

pub fn resolveItemForDevice(item: PrewarmItem, dev_info: root.DeviceInfo) PrewarmItem {
    return resolveItemForArch(item, root.mlx_sdpa_stock.stockArchChar(dev_info));
}

/// Monotonic generation token: incremented on every `start` and `stop`. Workers check
/// `g_gen.load(.acquire) != my_gen` before every item and during every backoff sleep.
var g_gen: std.atomic.Value(u64) = .init(0);
var g_active_workers: std.atomic.Value(u32) = .init(0);
var g_completed_items: std.atomic.Value(u64) = .init(0);
var g_failed_items: std.atomic.Value(u64) = .init(0);

pub fn generation() u64 {
    return g_gen.load(.acquire);
}

pub fn activeWorkerCount() u32 {
    return g_active_workers.load(.acquire);
}

pub fn completedItemCount() u64 {
    return g_completed_items.load(.acquire);
}

pub fn failedItemCount() u64 {
    return g_failed_items.load(.acquire);
}

/// Immediately signals any running background pre-warm worker to stop before its next item.
/// Never blocks on Metal or `MTLCompilerService`; safe to call repeatedly from any thread.
pub fn stop() void {
    _ = g_gen.fetchAdd(1, .acq_rel);
}

/// Returns true iff background pre-warm should launch automatically for this runtime.
pub fn shouldAutoStart(
    backend_kind: root.BackendKind,
    no_prewarm_env: bool,
    precompile_enabled: bool,
) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (backend_kind != .metal) return false;
    if (no_prewarm_env) return false;
    if (!precompile_enabled) return false;
    return SCHEDULE.len > 0;
}

/// Starts background pre-warm on a detached `QOS_CLASS_UTILITY` worker if eligible.
pub fn startIfEligible(
    target_ctx_id: u64,
    backend_kind: root.BackendKind,
    dev_info: root.DeviceInfo,
    no_prewarm_env: bool,
    compile_fn: CompileItemFn,
) void {
    if (!shouldAutoStart(backend_kind, no_prewarm_env, precompiled_metallibs.precompile_enabled)) return;
    _ = startWithItems(target_ctx_id, dev_info.supportsNax(), root.mlx_sdpa_stock.stockArchChar(dev_info), &SCHEDULE, compile_fn);
}

/// Internal/testable launcher accepting a custom schedule and compile callback.
/// Returns `true` if the worker thread was spawned, `false` on spawn failure.
pub fn startWithItems(
    target_ctx_id: u64,
    supports_nax: bool,
    arch_char: u8,
    items: []const PrewarmItem,
    compile_fn: CompileItemFn,
) bool {
    const my_gen = g_gen.fetchAdd(1, .acq_rel) + 1;
    _ = g_active_workers.fetchAdd(1, .acq_rel);
    const thread = std.Thread.spawn(.{}, workerMain, .{ my_gen, target_ctx_id, supports_nax, arch_char, items, compile_fn }) catch {
        _ = g_active_workers.fetchSub(1, .release);
        return false;
    };
    thread.detach();
    return true;
}

fn sleepBriefMs(ms: u32) void {
    var ts: std.c.timespec = .{
        .sec = 0,
        .nsec = @as(isize, @intCast(ms)) * 1_000_000,
    };
    _ = std.c.nanosleep(&ts, null);
}

fn workerMain(
    my_gen: u64,
    target_ctx_id: u64,
    supports_nax: bool,
    arch_char: u8,
    items: []const PrewarmItem,
    compile_fn: CompileItemFn,
) void {
    defer _ = g_active_workers.fetchSub(1, .release);

    if (comptime builtin.os.tag == .macos) {
        _ = darwin_qos.pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
    }

    for (items) |*item| {
        if (!itemEligibleForDevice(item.*, supports_nax)) continue;
        if (g_gen.load(.acquire) != my_gen) return;

        // Pause outside any RuntimeLease while any foreground compile is active so
        // background never contends with a live request inside MTLCompilerService.
        while (root.PipelineCache.foregroundCompilingCount() > 0) {
            if (g_gen.load(.acquire) != my_gen) return;
            sleepBriefMs(1);
        }
        if (g_gen.load(.acquire) != my_gen) return;

        const resolved = resolveItemForArch(item.*, arch_char);
        switch (compile_fn(target_ctx_id, &resolved)) {
            .ok => _ = g_completed_items.fetchAdd(1, .release),
            .failed => _ = g_failed_items.fetchAdd(1, .release),
            .stop => return,
        }
    }
}
