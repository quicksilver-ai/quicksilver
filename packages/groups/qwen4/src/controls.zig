// SPDX-License-Identifier: Apache-2.0
//! Exact bespoke Metal control wrappers for the 21 non-`.mlx` Qwen4 class-A rows.
//!
//! Every upstream reference blob is embedded verbatim from `../reference/` and verified
//! byte-for-byte against `../reference/PROVENANCE.tsv` via SHA-256 (`REF_BLOBS`).
//! Every launch wrapper compiles and dispatches exclusively through Quicksilver's single
//! `qs.custom_kernel.dispatch` / `PipelineCache.getOrCompile` path (zero MLX, zero second
//! MSL wrapper), matching the exact `#define` headers, template arguments, grid, and
//! threadgroup geometry of the pinned upstream host wrappers (cited per function).

const std = @import("std");
const qs = @import("quicksilver");
const ck = qs.custom_kernel;
const harness = @import("harness.zig");
const sign_lut = @import("../reference/turbonax/sign_lut.zig");

pub const PROVENANCE_TSV: []const u8 = @embedFile("../reference/PROVENANCE.tsv");

// ── Verbatim embedded upstream blobs (30 files, SHA-256 checked vs PROVENANCE.tsv) ──

pub const SRC_SAMPLE_TOPK_SHARD: []const u8 = @embedFile("../reference/plugins/sample_tree_topk_shard.metal");
pub const SRC_SAMPLE_TOPK_MERGE: []const u8 = @embedFile("../reference/plugins/sample_tree_topk_merge.metal");
pub const SRC_SAMPLE_MASS: []const u8 = @embedFile("../reference/plugins/sample_tree_mass.metal");
pub const SRC_DF2_SWIGLU: []const u8 = @embedFile("../reference/plugins/dflash2_swiglu.metal");
pub const SRC_DF2_QKV_SOLO: []const u8 = @embedFile("../reference/plugins/dflash2_qkv_norm_rope_solo.metal");
pub const SRC_DF2_QKV_BATCH: []const u8 = @embedFile("../reference/plugins/dflash2_qkv_norm_rope_batch.metal");
pub const SRC_DF2_KV_SEQ: []const u8 = @embedFile("../reference/plugins/dflash2_kv_norm_rope_seq.metal");
pub const SRC_DF2_KV_POSARR: []const u8 = @embedFile("../reference/plugins/dflash2_kv_norm_rope_posarr.metal");
pub const SRC_DF2_KV_POSARR_U: []const u8 = @embedFile("../reference/plugins/dflash2_kv_norm_rope_posarr_u.metal");
pub const SRC_DF2_RING_INPLACE: []const u8 = @embedFile("../reference/plugins/dflash2_ring_write_inplace.metal");
pub const SRC_DF2_RING_BATCH: []const u8 = @embedFile("../reference/plugins/dflash2_ring_write_batch.metal");
pub const SRC_DF2_POOL_IMPORT: []const u8 = @embedFile("../reference/plugins/dflash2_pool_import_row.metal");
pub const SRC_DF2_POOL_EXPORT: []const u8 = @embedFile("../reference/plugins/dflash2_pool_export_row.metal");

pub const SRC_TNX_MPP: []const u8 = @embedFile("../reference/turbonax/mpp.metal");
pub const SRC_TNX_SIGN_LUT_ZIG: []const u8 = @embedFile("../reference/turbonax/sign_lut.zig");
pub const SRC_TNX_LUT: []const u8 = @embedFile("../reference/turbonax/lut.metal");
pub const SRC_TNX_H4L_FAST_HDR: []const u8 = @embedFile("../reference/turbonax/h4l_fast_header.metal");
pub const SRC_TNX_EPILOGUE: []const u8 = @embedFile("../reference/turbonax/epilogue.metal");
pub const SRC_TNX_HINT8_GEMV: []const u8 = @embedFile("../reference/turbonax/hint8_gemv.metal");
pub const SRC_TNX_W8A16_B256: []const u8 = @embedFile("../reference/turbonax/hint8_w8a16_b256.metal");
pub const SRC_TNX_MOE_FUSED: []const u8 = @embedFile("../reference/turbonax/hint8_moe_fused.metal");
pub const SRC_TNX_HINT4L_MOE: []const u8 = @embedFile("../reference/turbonax/hint4l_moe.metal");
pub const SRC_TNX_HINT8_DECODE: []const u8 = @embedFile("../reference/turbonax/hint8_decode.metal");
pub const SRC_TNX_QSA: []const u8 = @embedFile("../reference/turbonax/qsa.metal");
pub const SRC_TNX_INT8_ATTN_QUANT: []const u8 = @embedFile("../reference/turbonax/int8_attn_quant.metal");

pub const SRC_KIT_ROWQMV_ROUTER: []const u8 = @embedFile("../reference/kit/rowqmv_router.metal");
pub const SRC_KIT_ROUTER_FMT: []const u8 = @embedFile("../reference/kit/router.fmt.metal");
pub const SRC_KIT_ROUTER_SOFTMAX_SUM: []const u8 = @embedFile("../reference/kit/router_softmax_sum.metal");
pub const SRC_KIT_ROUTER_GATE_DOT: []const u8 = @embedFile("../reference/kit/router_gate_dot.metal");
pub const SRC_KIT_ROUTER_GATE_STORE: []const u8 = @embedFile("../reference/kit/router_gate_store.metal");

pub const REF_BLOBS = [_]harness.RefBlob{
    .{ .local_path = "reference/plugins/sample_tree_topk_shard.metal", .bytes = SRC_SAMPLE_TOPK_SHARD },
    .{ .local_path = "reference/plugins/sample_tree_topk_merge.metal", .bytes = SRC_SAMPLE_TOPK_MERGE },
    .{ .local_path = "reference/plugins/sample_tree_mass.metal", .bytes = SRC_SAMPLE_MASS },
    .{ .local_path = "reference/plugins/dflash2_swiglu.metal", .bytes = SRC_DF2_SWIGLU },
    .{ .local_path = "reference/plugins/dflash2_qkv_norm_rope_solo.metal", .bytes = SRC_DF2_QKV_SOLO },
    .{ .local_path = "reference/plugins/dflash2_qkv_norm_rope_batch.metal", .bytes = SRC_DF2_QKV_BATCH },
    .{ .local_path = "reference/plugins/dflash2_kv_norm_rope_seq.metal", .bytes = SRC_DF2_KV_SEQ },
    .{ .local_path = "reference/plugins/dflash2_kv_norm_rope_posarr.metal", .bytes = SRC_DF2_KV_POSARR },
    .{ .local_path = "reference/plugins/dflash2_kv_norm_rope_posarr_u.metal", .bytes = SRC_DF2_KV_POSARR_U },
    .{ .local_path = "reference/plugins/dflash2_ring_write_inplace.metal", .bytes = SRC_DF2_RING_INPLACE },
    .{ .local_path = "reference/plugins/dflash2_ring_write_batch.metal", .bytes = SRC_DF2_RING_BATCH },
    .{ .local_path = "reference/plugins/dflash2_pool_import_row.metal", .bytes = SRC_DF2_POOL_IMPORT },
    .{ .local_path = "reference/plugins/dflash2_pool_export_row.metal", .bytes = SRC_DF2_POOL_EXPORT },
    .{ .local_path = "reference/turbonax/mpp.metal", .bytes = SRC_TNX_MPP },
    .{ .local_path = "reference/turbonax/sign_lut.zig", .bytes = SRC_TNX_SIGN_LUT_ZIG },
    .{ .local_path = "reference/turbonax/lut.metal", .bytes = SRC_TNX_LUT },
    .{ .local_path = "reference/turbonax/h4l_fast_header.metal", .bytes = SRC_TNX_H4L_FAST_HDR },
    .{ .local_path = "reference/turbonax/epilogue.metal", .bytes = SRC_TNX_EPILOGUE },
    .{ .local_path = "reference/turbonax/hint8_gemv.metal", .bytes = SRC_TNX_HINT8_GEMV },
    .{ .local_path = "reference/turbonax/hint8_w8a16_b256.metal", .bytes = SRC_TNX_W8A16_B256 },
    .{ .local_path = "reference/turbonax/hint8_moe_fused.metal", .bytes = SRC_TNX_MOE_FUSED },
    .{ .local_path = "reference/turbonax/hint4l_moe.metal", .bytes = SRC_TNX_HINT4L_MOE },
    .{ .local_path = "reference/turbonax/hint8_decode.metal", .bytes = SRC_TNX_HINT8_DECODE },
    .{ .local_path = "reference/turbonax/qsa.metal", .bytes = SRC_TNX_QSA },
    .{ .local_path = "reference/turbonax/int8_attn_quant.metal", .bytes = SRC_TNX_INT8_ATTN_QUANT },
    .{ .local_path = "reference/kit/rowqmv_router.metal", .bytes = SRC_KIT_ROWQMV_ROUTER },
    .{ .local_path = "reference/kit/router.fmt.metal", .bytes = SRC_KIT_ROUTER_FMT },
    .{ .local_path = "reference/kit/router_softmax_sum.metal", .bytes = SRC_KIT_ROUTER_SOFTMAX_SUM },
    .{ .local_path = "reference/kit/router_gate_dot.metal", .bytes = SRC_KIT_ROUTER_GATE_DOT },
    .{ .local_path = "reference/kit/router_gate_store.metal", .bytes = SRC_KIT_ROUTER_GATE_STORE },
};

const LUT_HEADER = sign_lut.SIGN_LUT_HEADER ++ "\n" ++ SRC_TNX_LUT;

// ── 1. EPI-01: attnGateMulRot ────────────────────────────────────────────────
// Source: davidtai/turbonax@9392872:src/qwen4/epilogue.zig:L827-L834,L1140-L1192
// Grid: (h_count * 32, m_rows, 1), TG: (32, 1, 1), TG mem: 0 B.

pub fn launchAttnGateMulRot(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    attn_out: qs.Tensor,
    q_proj: qs.Tensor,
    x_rot: qs.Tensor,
    h_count: i32,
    m_rows: i32,
    q_stride: i32,
) !void {
    const desc: ck.KernelDesc = .{
        .name = "tnx_attn_gate_mul_rot",
        .input_names = &.{ "attn_out", "q_proj" },
        .output_names = &.{"x_rot"},
        .source = SRC_TNX_EPILOGUE,
        .header = sign_lut.SIGN_LUT_HEADER ++ "#define EPI_MODE 2\n",
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "AT", .value = .{ .dtype = attn_out.dtype } },
        .{ .name = "QT", .value = .{ .dtype = q_proj.dtype } },
        .{ .name = "ROT_T", .value = .{ .dtype = x_rot.dtype } },
        .{ .name = "H_COUNT", .value = .{ .int = h_count } },
        .{ .name = "Q_STRIDE", .value = .{ .int = q_stride } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ attn_out, q_proj },
        &.{x_rot},
        &targs,
        .{ @intCast(h_count * 32), @intCast(m_rows), 1 },
        .{ 32, 1, 1 },
    );
}

// ── 2. LIN-01: rotateH8X + gemvH8PreRotated (served TNX_H8_GEMV_FAST=4) ──────
// Source: davidtai/turbonax@9392872:src/w8a8/hint8_gemv.zig:L162-L287,L510-L645
//   rotateX: Grid (ceil(K/(4*256))*128, M, 1), TG (128, 1, 1), TG mem: 0 B.
//   gemv (FAST=4): M=1,N<65536 -> fast_mode=3 (NSG=4,RPT=1,PAIR=1); N>=65536,M<=6 -> fast_mode=1 (NSG=4,RPT=2); else mode=0 (NSG=nsg).

const INV_SQRT_256_BITS: i32 = @bitCast(@as(f32, 0.0625)); // 1 / sqrt(256)

pub fn launchRotateH8X(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    x_rot: qs.Tensor,
    m: i32,
    k: i32,
) !void {
    const h_blk: i32 = 256;
    const nb = @divExact(k, h_blk);
    const desc: ck.KernelDesc = .{
        .name = "tnx_hint8_rot_bf16",
        .input_names = &.{"x"},
        .output_names = &.{"x_rot"},
        .source = "#define HINT8_STEP 1\n" ++ SRC_TNX_HINT8_GEMV,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "H_BLK", .value = .{ .int = h_blk } },
        .{ .name = "INVB", .value = .{ .int = INV_SQRT_256_BITS } },
        .{ .name = "OT", .value = .{ .dtype = x_rot.dtype } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{x},
        &.{x_rot},
        &targs,
        .{ @intCast(@divTrunc(nb + 3, 4) * 128), @intCast(m), 1 },
        .{ 128, 1, 1 },
    );
}

pub fn launchGemvH8PreRotatedServed(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: i32,
    n: i32,
    k: i32,
    nsg: i32,
    row_scale: bool,
) !void {
    // Matches resolveGemvFastMode(raw_mode=4, m, n, k, from_env=true) + resolveRowBBlk at hint8_gemv.zig:L228-L245,L539-L544.
    const fast_mode: u8 = blk: {
        if (m < 1 or m > 8 or n < 2048 or k < 2048) break :blk 0;
        if (n >= 65536 and m <= 6) break :blk 1;
        if (m == 1 and n < 65536) break :blk 3;
        break :blk 0;
    };
    const b_blk: i32 = if (row_scale and m >= 4 and @rem(k, 128) == 0) 128 else 256;
    const eff_nsg: i32 = switch (fast_mode) {
        1, 3 => 4,
        else => nsg,
    };
    const eff_rpt: i32 = if (fast_mode == 1) 2 else 1;
    const lpr: i32 = @divExact(b_blk, 16);
    const bn: i32 = eff_nsg * @divExact(32, lpr) * eff_rpt;
    const tg_x: i32 = eff_nsg * 32;
    const grid_x: i32 = @divTrunc(n + bn - 1, bn) * tg_x;

    const src: []const u8 = if (row_scale) switch (fast_mode) {
        1 => "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 4\n#define GEMV_RPT 2\n#define GEMV_PAIR 0\n#define GEMV_SMEM_X 0\n" ++ SRC_TNX_HINT8_GEMV,
        3 => "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 1\n#define GEMV_SMEM_X 0\n" ++ SRC_TNX_HINT8_GEMV,
        else => if (nsg == 2)
            "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 2\n" ++ SRC_TNX_HINT8_GEMV
        else
            "#define HINT8_STEP 2\n#define IS_ROW_MODE 1\n#define GEMV_NSG 4\n" ++ SRC_TNX_HINT8_GEMV,
    } else switch (fast_mode) {
        1 => "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n#define GEMV_RPT 2\n#define GEMV_PAIR 0\n#define GEMV_SMEM_X 0\n" ++ SRC_TNX_HINT8_GEMV,
        3 => "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n#define GEMV_RPT 1\n#define GEMV_PAIR 1\n#define GEMV_SMEM_X 0\n" ++ SRC_TNX_HINT8_GEMV,
        else => if (nsg == 2)
            "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 2\n" ++ SRC_TNX_HINT8_GEMV
        else
            "#define HINT8_STEP 2\n#define IS_ROW_MODE 0\n#define GEMV_NSG 4\n" ++ SRC_TNX_HINT8_GEMV,
    };
    const kname: []const u8 = if (row_scale) switch (fast_mode) {
        1 => "tnx_hint8_gemv_row_fast1",
        3 => "tnx_hint8_gemv_row_fast3",
        else => if (nsg == 2) "tnx_hint8_gemv_row_nsg2" else "tnx_hint8_gemv_row_nsg4",
    } else switch (fast_mode) {
        1 => "tnx_hint8_gemv_blk_fast1",
        3 => "tnx_hint8_gemv_blk_fast3",
        else => if (nsg == 2) "tnx_hint8_gemv_blk_nsg2" else "tnx_hint8_gemv_blk_nsg4",
    };

    const desc: ck.KernelDesc = .{
        .name = kname,
        .input_names = &.{ "x_rot", "wq", "ws" },
        .output_names = &.{"y"},
        .source = src,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "BM", .value = .{ .int = m } },
        .{ .name = "B_BLK", .value = .{ .int = b_blk } },
        .{ .name = "XT", .value = .{ .dtype = x_rot.dtype } },
        .{ .name = "TY", .value = .{ .dtype = y.dtype } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ x_rot, wq, ws },
        &.{y},
        &targs,
        .{ @intCast(grid_x), 1, 1 },
        .{ @intCast(tg_x), 1, 1 },
    );
}

// ── 3. LIN-03: gemvW8a16B256PreRotated (NAX MPP, served w8a16CfgForShape) ────
// Source: davidtai/turbonax@9392872:src/w8a8/hint8_w8a16_b256.zig:L24-L26,L168-L224,L387-L408
// Served config (plugins/qwen4_hint8/src/hint8_linear.zig:L337-L341):
//   N <= 4096 -> bn=32, ks=4; else -> bn=64, ks=2 (bm=16 default).
// Grid: (ceil(N/bn) * (bn/32)*ks*32, ceil(M/16), 1), TG: ((bn/32)*ks*32, 1, 1).

pub fn launchGemvW8a16B256PreRotated(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: i32,
    n: i32,
) !void {
    const bn: i32 = if (n <= 4096) 32 else 64;
    const ks: i32 = if (n <= 4096) 4 else 2;
    const bm: i32 = 16;
    const cb_per_tg: i32 = @divExact(bn, 32);
    const tg_threads: i32 = cb_per_tg * ks * 32;
    const grid_tgs: i32 = @divTrunc(n + bn - 1, bn);
    const grid_y: i32 = @divTrunc(m + bm - 1, bm);

    const src: []const u8 = if (bn == 32 and ks == 4)
        "#define W8A16_MULTI3 0\n#define BM_TILE 16\n#define CB_PER_TG 1\n#define KS_PER_TG 4\n" ++ SRC_TNX_W8A16_B256
    else
        "#define W8A16_MULTI3 0\n#define BM_TILE 16\n#define CB_PER_TG 2\n#define KS_PER_TG 2\n" ++ SRC_TNX_W8A16_B256;
    const kname: []const u8 = if (bn == 32 and ks == 4)
        "tnx_hint8_w8a16_b256_bn32_ks4"
    else
        "tnx_hint8_w8a16_b256_bn64_ks2";

    const desc: ck.KernelDesc = .{
        .name = kname,
        .input_names = &.{ "x_rot", "wq", "ws" },
        .output_names = &.{"y"},
        .source = src,
        .header = SRC_TNX_MPP,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = y.dtype } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ x_rot, wq, ws },
        &.{y},
        &targs,
        .{ @intCast(grid_tgs * tg_threads), @intCast(grid_y), 1 },
        .{ @intCast(tg_threads), 1, 1 },
    );
}

// ── 4. MOE-02: routerGemv + moeRouterTopK (kit) ──────────────────────────────
// Source (routerGemv): ddalcu/mlx-serve@7fbc9ab:src/sdk/blocks/qmm/rowqmv.zig:L188-L228
//   Grid: (256, E, 1), TG: (256, 1, 1), SG=8, MAX_ROWS=16.
// Source (moeRouterTopK): ddalcu/mlx-serve@7fbc9ab:src/sdk/blocks/moe/router_kernel.zig:L60-L155,L191-L360
//   Grid: (TG, rows, 1), TG: (TG, 1, 1) where TG = clamp(ceil(E/32)*32, 32, 256).

const ROUTER_TOPK_SOFTMAX_SRC: []const u8 = std.fmt.comptimePrint(SRC_KIT_ROUTER_FMT, .{
    "",
    "",
    "  rk[e] = float(logits[rbase + e]);",
    "",
    "",
    SRC_KIT_ROUTER_SOFTMAX_SUM,
    "    w = float(TOUT(fast::exp(float(logits[rbase + myidx]) - smax) * snorm));",
    "  for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));",
    "  w = w / float(TOUT(tot));",
    "",
});

const ROUTER_TOPK_SOFTMAX_GATE_SRC: []const u8 = std.fmt.comptimePrint(SRC_KIT_ROUTER_FMT, .{
    "",
    "threadgroup float gp[TG / 32];",
    "  rk[e] = float(logits[rbase + e]);",
    SRC_KIT_ROUTER_GATE_DOT,
    "",
    SRC_KIT_ROUTER_SOFTMAX_SUM,
    "    w = float(TOUT(fast::exp(float(logits[rbase + myidx]) - smax) * snorm));",
    "  for (int j = 0; j < NK; ++j) tot = float(TOUT(simd_shuffle(w, ushort(j)) + tot));",
    "  w = w / float(TOUT(tot));",
    SRC_KIT_ROUTER_GATE_STORE,
});

pub fn launchRouterGemv(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    w: qs.Tensor,
    rows_scalar: qs.Tensor,
    y: qs.Tensor,
    e: i32,
    d: i32,
) !void {
    const desc: ck.KernelDesc = .{
        .name = "msv_rowqmv_router",
        .input_names = &.{ "x", "w", "rows" },
        .output_names = &.{"y"},
        .source = SRC_KIT_ROWQMV_ROUTER,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "D", .value = .{ .int = d } },
        .{ .name = "E", .value = .{ .int = e } },
        .{ .name = "SG", .value = .{ .int = 8 } },
        .{ .name = "MAX_ROWS", .value = .{ .int = 16 } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ x, w, rows_scalar },
        &.{y},
        &targs,
        .{ 256, @intCast(e), 1 },
        .{ 256, 1, 1 },
    );
}

pub fn launchMoeRouterTopK(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    logits: qs.Tensor,
    gx_opt: ?qs.Tensor,
    gw_opt: ?qs.Tensor,
    inds_out: qs.Tensor,
    scores_out: qs.Tensor,
    gate_out_opt: ?qs.Tensor,
    rows: i32,
    num_experts: i32,
    topk: i32,
    gate_k: i32,
) !void {
    const rounded = @divTrunc(num_experts + 31, 32) * 32;
    const tg: i32 = @max(@as(i32, 32), @min(@as(i32, 256), rounded));
    const with_gate = (gx_opt != null and gw_opt != null and gate_out_opt != null);

    if (with_gate) {
        const desc: ck.KernelDesc = .{
            .name = "mlxserve_moe_router_softmax_gate",
            .input_names = &.{ "logits", "gx", "gw" },
            .output_names = &.{ "inds", "scores", "glogit" },
            .source = ROUTER_TOPK_SOFTMAX_GATE_SRC,
        };
        const targs = [_]ck.TemplateBinding{
            .{ .name = "GK", .value = .{ .int = gate_k } },
            .{ .name = "TOUT", .value = .{ .dtype = scores_out.dtype } },
            .{ .name = "NE", .value = .{ .int = num_experts } },
            .{ .name = "NK", .value = .{ .int = topk } },
            .{ .name = "TG", .value = .{ .int = tg } },
            .{ .name = "NORM", .value = .{ .int = 1 } },
        };
        try ck.dispatch(
            allocator,
            dev,
            cache,
            enc,
            desc,
            &.{ logits, gx_opt.?, gw_opt.? },
            &.{ inds_out, scores_out, gate_out_opt.? },
            &targs,
            .{ @intCast(tg), @intCast(rows), 1 },
            .{ @intCast(tg), 1, 1 },
        );
    } else {
        const desc: ck.KernelDesc = .{
            .name = "mlxserve_moe_router_softmax",
            .input_names = &.{"logits"},
            .output_names = &.{ "inds", "scores" },
            .source = ROUTER_TOPK_SOFTMAX_SRC,
        };
        const targs = [_]ck.TemplateBinding{
            .{ .name = "TOUT", .value = .{ .dtype = scores_out.dtype } },
            .{ .name = "NE", .value = .{ .int = num_experts } },
            .{ .name = "NK", .value = .{ .int = topk } },
            .{ .name = "TG", .value = .{ .int = tg } },
            .{ .name = "NORM", .value = .{ .int = 1 } },
        };
        try ck.dispatch(
            allocator,
            dev,
            cache,
            enc,
            desc,
            &.{logits},
            &.{ inds_out, scores_out },
            &targs,
            .{ @intCast(tg), @intCast(rows), 1 },
            .{ @intCast(tg), 1, 1 },
        );
    }
}

// ── 5. MOE-06: moeGemvStage1B256 ─────────────────────────────────────────────
// Source: davidtai/turbonax@9392872:src/w8a8/hint8_moe_fused.zig:L1315-L1340,L6290-L6380,L6415-L6439
// Default: NSG=8, ROWS_SG=1 -> cols_per_tg=8, tg_threads=256.
// Grid: (ceil(n_out/8)*256, m_rows*topk, 1), TG: (256, 1, 1), TG mem: 0 B.

pub fn launchMoeGemvStage1B256(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    w_gu: qs.Tensor,
    ws_gu: qs.Tensor,
    inds: qs.Tensor,
    y1: qs.Tensor,
    m_rows: i32,
    k_dim: i32,
    n_out: i32,
    topk: i32,
) !void {
    const nsg: i32 = 8;
    const rows_sg: i32 = 1;
    const total_pairs = m_rows * topk;
    const cols_per_tg = nsg * rows_sg;
    const n_blocks = @divTrunc(n_out + cols_per_tg - 1, cols_per_tg);
    const tg_threads = nsg * 32;

    const desc: ck.KernelDesc = .{
        .name = "hint8_moe_gemv_stage1_v24",
        .input_names = &.{ "X_ROT", "W_GU", "WS_GU", "INDS" },
        .output_names = &.{"Y1"},
        .source = SRC_TNX_MOE_FUSED,
        .header = "#define FUSED_MOE_MODE 24\n#define WITH_SHARED 0\n",
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "XT", .value = .{ .dtype = x_rot.dtype } },
        .{ .name = "IND_T", .value = .{ .dtype = inds.dtype } },
        .{ .name = "OT", .value = .{ .dtype = y1.dtype } },
        .{ .name = "K", .value = .{ .int = k_dim } },
        .{ .name = "N_OUT", .value = .{ .int = n_out } },
        .{ .name = "TOPK", .value = .{ .int = topk } },
        .{ .name = "TOTAL_PAIRS", .value = .{ .int = total_pairs } },
        .{ .name = "NSG", .value = .{ .int = nsg } },
        .{ .name = "ROWS_SG", .value = .{ .int = rows_sg } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ x_rot, w_gu, ws_gu, inds },
        &.{y1},
        &targs,
        .{ @intCast(n_blocks * tg_threads), @intCast(total_pairs), 1 },
        .{ @intCast(tg_threads), 1, 1 },
    );
}

// ── 6. MOE-15: moeGroupSmallM + moeGroupedGemvHint4lB256 (served modes) ──────
// Source (group): davidtai/turbonax@9392872:src/w8a8/hint8_moe_fused.zig:L1591-L1615,L2045-L2147
//   Grid: (256, 1, 1), TG: (256, 1, 1).
// Source (gemv): davidtai/turbonax@9392872:src/hint4l/moe.zig:L2693-L2750,L7557-L7725
//   Served: GRP_FAST=1, GRP_S2_ITERS=2, S2_REUSE=2 (for !is_stage1, K=512, total_pairs>=32), S1_REUSE=0, M17_CNT1_FAST=0.
//   Grid: (32, ceil(N / (sgs * 2 * s2_iters)) * sgs, max_u), TG: (32, 8, 1).

pub fn launchMoeGroupSmallM(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    inds: qs.Tensor,
    active_exp: qs.Tensor,
    exp_off: qs.Tensor,
    num_active: qs.Tensor,
    sorted_pair: qs.Tensor,
    e_cnt: i32,
) !void {
    const desc: ck.KernelDesc = .{
        .name = "hint8_moe_group_small_m",
        .input_names = &.{"INDS"},
        .output_names = &.{ "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR" },
        .source = SRC_TNX_MOE_FUSED,
        .header = "#define FUSED_MOE_MODE 11\n#include <metal_atomic>\n",
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "E", .value = .{ .int = e_cnt } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{inds},
        &.{ active_exp, exp_off, num_active, sorted_pair },
        &targs,
        .{ 256, 1, 1 },
        .{ 256, 1, 1 },
    );
}

pub fn launchMoeGroupedGemvHint4lB256Served(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    w: qs.Tensor,
    ms: qs.Tensor,
    ws: qs.Tensor,
    active_exp: qs.Tensor,
    exp_off: qs.Tensor,
    num_active: qs.Tensor,
    sorted_pair: qs.Tensor,
    scores: qs.Tensor,
    y: qs.Tensor,
    n: i32,
    k: i32,
    topk: i32,
    total_pairs: i32,
    max_u: i32,
    is_stage1: bool,
    apply_score: bool,
) !void {
    // Served env (`qwen4_hint4l.env` at pin 14cc232):
    //   TNX_H4L_GRP_FAST=1, TNX_H4L_GRP_S2_ITERS=2, TNX_H4L_S2_REUSE=2,
    //   TNX_H4L_S2_REUSE_MIN_P=32, TNX_H4L_S1_REUSE=0, TNX_H4L_M17_CNT1_FAST=0.
    const sgs: i32 = 8;
    const s2_iters: i32 = if (k == 512 and @rem(n, sgs * 4) == 0) 2 else 1;
    const use_s2_reuse2 = (!is_stage1 and k == 512 and total_pairs >= 32);
    const cols_per_tg: i32 = sgs * 2 * s2_iters;
    const n_blocks: i32 = @divTrunc(n + cols_per_tg - 1, cols_per_tg);

    const kname: []const u8 = if (use_s2_reuse2) "hint4l_moe_s2_reuse2" else "hint4l_moe_grouped_gemv_fast";
    const hdr: []const u8 = if (use_s2_reuse2)
        "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n#define H4_S2_REUSE 2\n" ++ LUT_HEADER ++ "\n" ++ SRC_TNX_H4L_FAST_HDR
    else
        "#define HINT4_MOE_MODE 17\n#define HINT4_N_LUT 16\n#define GROUP_SIZE 16\n" ++ LUT_HEADER ++ "\n" ++ SRC_TNX_H4L_FAST_HDR;

    const desc: ck.KernelDesc = .{
        .name = kname,
        .input_names = &.{ "X_ROT", "W", "MS", "WS", "ACTIVE_EXP", "EXP_OFF", "NUM_ACTIVE", "SORTED_PAIR", "SCORES" },
        .output_names = &.{"Y"},
        .source = SRC_TNX_HINT4L_MOE,
        .header = hdr,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = y.dtype } },
        .{ .name = "XT", .value = .{ .dtype = x_rot.dtype } },
        .{ .name = "ST", .value = .{ .dtype = scores.dtype } },
        .{ .name = "K", .value = .{ .int = k } },
        .{ .name = "N", .value = .{ .int = n } },
        .{ .name = "K_TOP", .value = .{ .int = topk } },
        .{ .name = "IS_STAGE1", .value = .{ .int = @intFromBool(is_stage1) } },
        .{ .name = "APPLY_SCORE", .value = .{ .int = @intFromBool(apply_score) } },
        .{ .name = "S2_ITERS", .value = .{ .int = s2_iters } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ x_rot, w, ms, ws, active_exp, exp_off, num_active, sorted_pair, scores },
        &.{y},
        &targs,
        .{ 32, @intCast(n_blocks * sgs), @intCast(max_u) },
        .{ 32, @intCast(sgs), 1 },
    );
}

// ── 7. MOE-19: unpackHint4lMoeToI8 (served UNPACK_V4=3) ──────────────────────
// Source: davidtai/turbonax@9392872:src/hint4l/moe.zig:L1731-L1778,L3524-L3608
// Grid: (ceil(total_rows * (K/16) / (256*32)) * 256, 1, 1), TG: (256, 1, 1).

pub fn launchUnpackHint4lMoeToI8Served(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    w: qs.Tensor,
    ms: qs.Tensor,
    out_i8: qs.Tensor,
    e: i32,
    n: i32,
    k: i32,
) !void {
    const total_rows = e * n;
    const k_chunks16: usize = @intCast(@divExact(k, 16));
    const total_chunks16: usize = @as(usize, @intCast(total_rows)) * k_chunks16;
    const chunks_per_tg: usize = 256 * 32;
    const num_tgs: usize = (total_chunks16 + chunks_per_tg - 1) / chunks_per_tg;

    const desc: ck.KernelDesc = .{
        .name = "hint4l_moe_unpack_i8_v4_3",
        .input_names = &.{ "W", "MS" },
        .output_names = &.{"Q"},
        .source = SRC_TNX_HINT4L_MOE,
        .header = "#define HINT4_MOE_MODE 1\n#define HINT4_N_LUT 16\n#define UNPACK_V4 3\n#define WITH_DEP 0\n" ++ LUT_HEADER,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "K", .value = .{ .int = k } },
        .{ .name = "GROUP_SIZE", .value = .{ .int = 16 } },
        .{ .name = "TOTAL_ROWS", .value = .{ .int = total_rows } },
        .{ .name = "ROW_OFF", .value = .{ .int = 0 } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ w, ms },
        &.{out_i8},
        &targs,
        .{ @intCast(num_tgs * 256), 1, 1 },
        .{ 256, 1, 1 },
    );
}

// ── 8. ATT-02: qsaPrepIdxQ ───────────────────────────────────────────────────
// Source: davidtai/turbonax@9392872:src/attention/qsa.zig:L16,L38,L1542-L1642
// Grid: (n_q * 4 * 32, 1, 1), TG: (128, 1, 1).

pub fn launchQsaPrepIdxQ(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    qk: qs.Tensor,
    q_norm: qs.Tensor,
    pos: qs.Tensor,
    params_t: qs.Tensor,
    out: qs.Tensor,
    n_q: i32,
) !void {
    const desc: ck.KernelDesc = .{
        .name = "tnx_qsa_prep_idx_q",
        .input_names = &.{ "QK", "QNORM", "POS", "PARAMS" },
        .output_names = &.{"OUT"},
        .source = "#define QSA_KERNEL 19\n" ++ SRC_TNX_QSA,
        .header = "#define QSA_HEADER_STD\n" ++ SRC_TNX_QSA,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "QNORM_T", .value = .{ .dtype = q_norm.dtype } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ qk, q_norm, pos, params_t },
        &.{out},
        &targs,
        .{ @intCast(n_q * 4 * 32), 1, 1 },
        .{ 128, 1, 1 },
    );
}

// ── 9. ATT-04: qsaQuantPooledK ───────────────────────────────────────────────
// Source: davidtai/turbonax@9392872:src/attention/qsa.zig:L2015-L2031 + src/dit/int8_attn.zig:L87-L129
// Grid: (ceil(num_blk / 8) * 256, 1, 1), TG: (256, 1, 1), SG=8, D=128, ROWS=1.

pub fn launchQsaQuantPooledK(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    pooled_k_4d: qs.Tensor,
    eps_scalar: qs.Tensor,
    q_out: qs.Tensor,
    scales_out: qs.Tensor,
    num_blk: i32,
) !void {
    const sg: i32 = 8;
    const grid_x: i32 = @divTrunc(num_blk + sg - 1, sg) * 32 * sg;
    const desc: ck.KernelDesc = .{
        .name = "msv_int8_quant_rows_contig",
        .input_names = &.{ "x", "mean", "eps" },
        .output_names = &.{ "q", "scales" },
        .source = SRC_TNX_INT8_ATTN_QUANT,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "SG", .value = .{ .int = sg } },
        .{ .name = "T", .value = .{ .dtype = pooled_k_4d.dtype } },
        .{ .name = "D", .value = .{ .int = 128 } },
        .{ .name = "ROWS", .value = .{ .int = 1 } },
        .{ .name = "HAS_MEAN", .value = .{ .bool_ = false } },
        .{ .name = "DIVIDE", .value = .{ .bool_ = true } },
        .{ .name = "CONTIG", .value = .{ .bool_ = true } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ pooled_k_4d, pooled_k_4d, eps_scalar },
        &.{ q_out, scales_out },
        &targs,
        .{ @intCast(grid_x), 1, 1 },
        .{ @intCast(32 * sg), 1, 1 },
    );
}

// ── 10. ATT-17: qsaTailCommitBatch ───────────────────────────────────────────
// Source: davidtai/turbonax@9392872:src/attention/qsa.zig:L16,L69,L6673-L6845
// Grid: (dim, max_cat_len, k_cnt), TG: (dim, 1, 1), QSA_TAIL_COMMIT_MAX_SLOTS=24.

pub const QSA_TAIL_COMMIT_MAX_SLOTS: usize = 24;

pub fn launchQsaTailCommitBatch(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    raw_k_all: qs.Tensor,
    meta: qs.Tensor,
    tails: [QSA_TAIL_COMMIT_MAX_SLOTS]qs.Tensor,
    full_k_out: qs.Tensor,
    new_tails_out: qs.Tensor,
    dim: i32,
    max_cat_len: i32,
    k_cnt: i32,
    ratio: i32,
) !void {
    const in_names = [_][]const u8{
        "raw_k_all", "meta",
        "tail0",     "tail1",  "tail2",  "tail3",  "tail4",  "tail5",
        "tail6",     "tail7",  "tail8",  "tail9",  "tail10", "tail11",
        "tail12",    "tail13", "tail14", "tail15", "tail16", "tail17",
        "tail18",    "tail19", "tail20", "tail21", "tail22", "tail23",
    };
    var ins: [2 + QSA_TAIL_COMMIT_MAX_SLOTS]qs.Tensor = undefined;
    ins[0] = raw_k_all;
    ins[1] = meta;
    for (0..QSA_TAIL_COMMIT_MAX_SLOTS) |i| ins[2 + i] = tails[i];

    const desc: ck.KernelDesc = .{
        .name = "tnx_qsa_tail_commit_batch",
        .input_names = &in_names,
        .output_names = &.{ "full_k_out", "new_tails_out" },
        .source = "#define QSA_KERNEL 38\n" ++ SRC_TNX_QSA,
        .header = "#define QSA_HEADER_STD\n" ++ SRC_TNX_QSA,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = raw_k_all.dtype } },
        .{ .name = "RATIO", .value = .{ .int = ratio } },
        .{ .name = "D", .value = .{ .int = dim } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &ins,
        &.{ full_k_out, new_tails_out },
        &targs,
        .{ @intCast(dim), @intCast(max_cat_len), @intCast(k_cnt) },
        .{ @intCast(dim), 1, 1 },
    );
}

// ── 11. HEAD-04: h8ToQ2Q4G64 ─────────────────────────────────────────────────
// Source: davidtai/turbonax@9392872:src/w8a8/hint8_decode.zig:L78,L83,L573-L585,L629-L641,L1377-L1417,L1666-L1710
// Grid: (ceil(N*(K/64)/256)*256, 1, 1), TG: (256, 1, 1).

pub fn launchQuantizeHint8ToQ2G64(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    wq: qs.Tensor,
    ws: qs.Tensor,
    wq_q2: qs.Tensor,
    ws_q2: qs.Tensor,
    wb_q2: qs.Tensor,
    n: i32,
    k: i32,
) !void {
    const total_g: u64 = @intCast(@as(i64, n) * @as(i64, @divExact(k, 64)));
    const grid_x: u32 = @intCast(((total_g + 255) / 256) * 256);
    const desc: ck.KernelDesc = .{
        .name = "tnx_hint8_to_q2_g64",
        .input_names = &.{ "wq", "ws" },
        .output_names = &.{ "wq_q2", "ws_q2", "wb_q2" },
        .source = "#define HINT8_STEP 14\n#define IS_ROW_MODE 0\n" ++ SRC_TNX_HINT8_DECODE,
    };
    try ck.dispatch(allocator, dev, cache, enc, desc, &.{ wq, ws }, &.{ wq_q2, ws_q2, wb_q2 }, &.{}, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });
}

pub fn launchQuantizeHint8ToQ4G64(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    wq: qs.Tensor,
    ws: qs.Tensor,
    wq_q4: qs.Tensor,
    ws_q4: qs.Tensor,
    n: i32,
    k: i32,
) !void {
    const total_g: u64 = @intCast(@as(i64, n) * @as(i64, @divExact(k, 64)));
    const grid_x: u32 = @intCast(((total_g + 255) / 256) * 256);
    const desc: ck.KernelDesc = .{
        .name = "tnx_hint8_to_q4_g64",
        .input_names = &.{ "wq", "ws" },
        .output_names = &.{ "wq_q4", "ws_q4" },
        .source = "#define HINT8_STEP 9\n#define IS_ROW_MODE 0\n" ++ SRC_TNX_HINT8_DECODE,
    };
    try ck.dispatch(allocator, dev, cache, enc, desc, &.{ wq, ws }, &.{ wq_q4, ws_q4 }, &.{}, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });
}

// ── 12. KIT-02: cacheOpsAppend ───────────────────────────────────────────────
// Source: ddalcu/mlx-serve@7fbc9ab:src/sdk/kv/cache.zig:L782-L855,L972-L986
// Contiguous 4D slice_update writing [B, H, NEW_LEN, D] into [B, H, CAP, D] at seq offset.

const KIT_KV_APPEND_4D_SRC =
    \\const uint tid = thread_position_in_grid.x;
    \\const uint total = uint(B) * uint(H) * uint(NEW_LEN) * uint(D);
    \\if (tid >= total) return;
    \\const uint d = tid % uint(D);
    \\const uint t0 = tid / uint(D);
    \\const uint s = t0 % uint(NEW_LEN);
    \\const uint bh = t0 / uint(NEW_LEN);
    \\const uint dst_idx = ((bh * uint(CAP)) + (uint(OFF) + s)) * uint(D) + d;
    \\dst[dst_idx] = src[tid];
    \\
;

pub fn launchKvAppend4D(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    src: qs.Tensor,
    dst: qs.Tensor,
    b: i32,
    h: i32,
    new_len: i32,
    cap: i32,
    d: i32,
    offset: i32,
) !void {
    const total: u32 = @intCast(b * h * new_len * d);
    const grid_x: u32 = ((total + 255) / 256) * 256;
    const desc: ck.KernelDesc = .{
        .name = "kit_kv_append_4d",
        .input_names = &.{"src"},
        .output_names = &.{"dst"},
        .source = KIT_KV_APPEND_4D_SRC,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "B", .value = .{ .int = b } },
        .{ .name = "H", .value = .{ .int = h } },
        .{ .name = "NEW_LEN", .value = .{ .int = new_len } },
        .{ .name = "CAP", .value = .{ .int = cap } },
        .{ .name = "D", .value = .{ .int = d } },
        .{ .name = "OFF", .value = .{ .int = offset } },
    };
    try ck.dispatch(allocator, dev, cache, enc, desc, &.{src}, &.{dst}, &targs, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });
}

// ── 13-15. SMP-05 / SMP-06 / SMP-07: sampling tree kernels (plugins) ─────────
// Source: davidtai/plugins@14cc232:plugins/qwen4_hint8/kernels/sample_tree_{topk_shard,topk_merge,mass}.metal

pub fn launchSampleTopkShard(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    logits: qs.Tensor,
    suppress: qs.Tensor,
    lparams: qs.Tensor,
    shard_vals: qs.Tensor,
    shard_ids: qs.Tensor,
    rows: i32,
    vocab: i32,
    stride: i32,
    shards: i32,
    use_mask: bool,
    k_cap: i32,
) !void {
    const desc: ck.KernelDesc = .{
        .name = "msv_qwen4_sample_topk_shard",
        .input_names = &.{ "LOGITS", "SUPPRESS", "LPARAMS" },
        .output_names = &.{ "SHARD_VALS", "SHARD_IDS" },
        .source = SRC_SAMPLE_TOPK_SHARD,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = logits.dtype } },
        .{ .name = "V", .value = .{ .int = vocab } },
        .{ .name = "STRIDE", .value = .{ .int = stride } },
        .{ .name = "SHARDS", .value = .{ .int = shards } },
        .{ .name = "W", .value = .{ .int = rows } },
        .{ .name = "MASK", .value = .{ .int = if (use_mask) 1 else 0 } },
        .{ .name = "K_CAP", .value = .{ .int = k_cap } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ logits, suppress, lparams },
        &.{ shard_vals, shard_ids },
        &targs,
        .{ @intCast(shards * 256), @intCast(rows), 1 },
        .{ 256, 1, 1 },
    );
}

pub fn launchSampleTopkMerge(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    shard_vals: qs.Tensor,
    shard_ids: qs.Tensor,
    lparams: qs.Tensor,
    draft_toks: qs.Tensor,
    topk_ids: qs.Tensor,
    topk_probs: qs.Tensor,
    accept_p: qs.Tensor,
    rows: i32,
    shards: i32,
    k_cap: i32,
    has_draft: i32,
) !void {
    const desc: ck.KernelDesc = .{
        .name = "msv_qwen4_sample_topk_merge",
        .input_names = &.{ "SHARD_VALS", "SHARD_IDS", "LPARAMS", "DRAFT_TOKS" },
        .output_names = &.{ "TOPK_IDS", "TOPK_PROBS", "ACCEPT_P" },
        .source = SRC_SAMPLE_TOPK_MERGE,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "SHARDS", .value = .{ .int = shards } },
        .{ .name = "W", .value = .{ .int = rows } },
        .{ .name = "K_CAP", .value = .{ .int = k_cap } },
        .{ .name = "HAS_DRAFT", .value = .{ .int = has_draft } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ shard_vals, shard_ids, lparams, draft_toks },
        &.{ topk_ids, topk_probs, accept_p },
        &targs,
        .{ 256, @intCast(rows), 1 },
        .{ 256, 1, 1 },
    );
}

pub fn launchSampleMass(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    logits: qs.Tensor,
    suppress: qs.Tensor,
    lparams: qs.Tensor,
    pmass: qs.Tensor,
    rows: i32,
    vocab: i32,
    stride: i32,
    shards: i32,
    use_mask: bool,
) !void {
    const desc: ck.KernelDesc = .{
        .name = "msv_qwen4_sample_mass",
        .input_names = &.{ "LOGITS", "SUPPRESS", "LPARAMS" },
        .output_names = &.{"PMASS"},
        .source = SRC_SAMPLE_MASS,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = logits.dtype } },
        .{ .name = "V", .value = .{ .int = vocab } },
        .{ .name = "STRIDE", .value = .{ .int = stride } },
        .{ .name = "SHARDS", .value = .{ .int = shards } },
        .{ .name = "W", .value = .{ .int = rows } },
        .{ .name = "MASK", .value = .{ .int = if (use_mask) 1 else 0 } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ logits, suppress, lparams },
        &.{pmass},
        &targs,
        .{ @intCast(shards * 256), @intCast(rows), 1 },
        .{ 256, 1, 1 },
    );
}

// ── 16-19. DRF-04..07: DFlash2 bespoke Metal kernels (plugins) ───────────────
// Source: davidtai/plugins@14cc232:plugins/qwen4_hint8/src/dflash2.zig

pub fn launchDflash2Swiglu(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    gu: qs.Tensor,
    act: qs.Tensor,
    b_len: i32,
    inter: i32,
) !void {
    // dflash2.zig:L14193-L14199; Grid: (b_len * inter, 1, 1), TG: (256, 1, 1).
    const desc: ck.KernelDesc = .{
        .name = "msv_q4dflash2_swiglu",
        .input_names = &.{"gu"},
        .output_names = &.{"act"},
        .source = SRC_DF2_SWIGLU,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = gu.dtype } },
        .{ .name = "I", .value = .{ .int = inter } },
    };
    try ck.dispatch(allocator, dev, cache, enc, desc, &.{gu}, &.{act}, &targs, .{ @intCast(b_len * inter), 1, 1 }, .{ 256, 1, 1 });
}

pub fn launchDflash2QkvNormRope(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    is_batch: bool,
    qkv: qs.Tensor,
    q_norm: qs.Tensor,
    k_norm: qs.Tensor,
    pos_arr: qs.Tensor,
    fmeta: qs.Tensor,
    q_out: qs.Tensor,
    k_out: qs.Tensor,
    v_out: qs.Tensor,
    bsz: i32,
    q_len: i32,
    hq: i32,
    hkv: i32,
    hd: i32,
) !void {
    // dflash2.zig:L13250-L13314; Grid: (32, q_len, bsz * (hq + 2*hkv)), TG: (32, 1, 1).
    const desc: ck.KernelDesc = .{
        .name = if (is_batch) "msv_q4dflash2_qkv_norm_rope_batch" else "msv_q4dflash2_qkv_norm_rope",
        .input_names = &.{ "qkv", "q_norm", "k_norm", "pos_arr", "fmeta" },
        .output_names = &.{ "q_out", "k_out", "v_out" },
        .source = if (is_batch) SRC_DF2_QKV_BATCH else SRC_DF2_QKV_SOLO,
        .header = "#include <metal_simdgroup>\n",
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = qkv.dtype } },
        .{ .name = "HQ", .value = .{ .int = hq } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
        .{ .name = "TRAD", .value = .{ .int = 0 } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ qkv, q_norm, k_norm, pos_arr, fmeta },
        &.{ q_out, k_out, v_out },
        &targs,
        .{ 32, @intCast(q_len), @intCast(bsz * (hq + 2 * hkv)) },
        .{ 32, 1, 1 },
    );
}

pub fn launchDflash2KvNormRope(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    pos_is_array: bool,
    kv_in: qs.Tensor,
    k_norm: qs.Tensor,
    pos_arr: qs.Tensor,
    fmeta: qs.Tensor,
    k_out: qs.Tensor,
    v_out: qs.Tensor,
    seq: i32,
    hkv: i32,
    hd: i32,
) !void {
    // dflash2.zig:L13715-L13772; Grid: (32, seq, 2 * hkv), TG: (32, 1, 1).
    const desc: ck.KernelDesc = .{
        .name = if (pos_is_array) "msv_q4dflash2_kv_norm_rope_posarr" else "msv_q4dflash2_kv_norm_rope",
        .input_names = &.{ "kv", "k_norm", "pos_arr", "fmeta" },
        .output_names = &.{ "k_out", "v_out" },
        .source = if (pos_is_array) SRC_DF2_KV_POSARR else SRC_DF2_KV_SEQ,
        .header = "#include <metal_simdgroup>\n",
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = kv_in.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
        .{ .name = "TRAD", .value = .{ .int = 0 } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ kv_in, k_norm, pos_arr, fmeta },
        &.{ k_out, v_out },
        &targs,
        .{ 32, @intCast(seq), @intCast(2 * hkv) },
        .{ 32, 1, 1 },
    );
}

pub fn launchDflash2KvNormRopePosArrUnified(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    kv_in: qs.Tensor,
    k_norm: qs.Tensor,
    pos_arr: qs.Tensor,
    fmeta: qs.Tensor,
    kv_out: qs.Tensor,
    seq: i32,
    hkv: i32,
    hd: i32,
) !void {
    // dflash2.zig:L13941-L13984; Grid: (32, seq, 2 * hkv), TG: (32, 1, 1).
    const desc: ck.KernelDesc = .{
        .name = "msv_q4dflash2_kv_norm_rope_posarr_u",
        .input_names = &.{ "kv", "k_norm", "pos_arr", "fmeta" },
        .output_names = &.{"kv_out"},
        .source = SRC_DF2_KV_POSARR_U,
        .header = "#include <metal_simdgroup>\n",
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = kv_in.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
        .{ .name = "TRAD", .value = .{ .int = 0 } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ kv_in, k_norm, pos_arr, fmeta },
        &.{kv_out},
        &targs,
        .{ 32, @intCast(seq), @intCast(2 * hkv) },
        .{ 32, 1, 1 },
    );
}

pub fn launchDflash2RingWriteInplace(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    kv_in: qs.Tensor,
    kv_buf: qs.Tensor,
    dep_in: qs.Tensor,
    meta: qs.Tensor,
    dep_out: qs.Tensor,
    hkv: i32,
    hd: i32,
    p_rows: i32,
) !void {
    // dflash2.zig:L10775-L10793; Grid: (hd, 2 * hkv, p_rows), TG: (hd, 1, 1).
    const desc: ck.KernelDesc = .{
        .name = "msv_df2_ring_write_inplace",
        .input_names = &.{ "kv_in", "kv_buf", "dep_in", "meta" },
        .output_names = &.{"dep_out"},
        .source = SRC_DF2_RING_INPLACE,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = kv_buf.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ kv_in, kv_buf, dep_in, meta },
        &.{dep_out},
        &targs,
        .{ @intCast(hd), @intCast(2 * hkv), @intCast(p_rows) },
        .{ @intCast(hd), 1, 1 },
    );
}

pub fn launchDflash2RingWriteBatch(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    kv_all: qs.Tensor,
    pool_kv: qs.Tensor,
    dep: qs.Tensor,
    dst_meta: qs.Tensor,
    sync_out: qs.Tensor,
    hkv: i32,
    hd: i32,
    ring_cap: i32,
    m_acc: i32,
) !void {
    // dflash2.zig:L10869-L10885; Grid: (hd, 2 * hkv, m_acc), TG: (hd, 1, 1).
    const desc: ck.KernelDesc = .{
        .name = "msv_q4dflash2_ring_write_batch",
        .input_names = &.{ "kv_all", "pool_kv", "dep", "dst_meta" },
        .output_names = &.{"sync_out"},
        .source = SRC_DF2_RING_BATCH,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = pool_kv.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
        .{ .name = "RING_CAP", .value = .{ .int = ring_cap } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ kv_all, pool_kv, dep, dst_meta },
        &.{sync_out},
        &targs,
        .{ @intCast(hd), @intCast(2 * hkv), @intCast(m_acc) },
        .{ @intCast(hd), 1, 1 },
    );
}

pub fn launchDflash2PoolImportRow(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    src_kv: qs.Tensor,
    pool_kv: qs.Tensor,
    dep: qs.Tensor,
    meta: qs.Tensor,
    sync_out: qs.Tensor,
    hkv: i32,
    hd: i32,
    src_len: i32,
) !void {
    // dflash2.zig:L10889-L10907; Grid: (hd, 2 * hkv, src_len), TG: (hd, 1, 1).
    const desc: ck.KernelDesc = .{
        .name = "msv_q4dflash2_pool_import_row",
        .input_names = &.{ "src_kv", "pool_kv", "dep", "meta" },
        .output_names = &.{"sync_out"},
        .source = SRC_DF2_POOL_IMPORT,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = pool_kv.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ src_kv, pool_kv, dep, meta },
        &.{sync_out},
        &targs,
        .{ @intCast(hd), @intCast(2 * hkv), @intCast(src_len) },
        .{ @intCast(hd), 1, 1 },
    );
}

pub fn launchDflash2PoolExportRow(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    pool_kv: qs.Tensor,
    dep: qs.Tensor,
    meta: qs.Tensor,
    out_kv: qs.Tensor,
    hkv: i32,
    hd: i32,
    ring_cap: i32,
) !void {
    // dflash2.zig:L10911-L10930; Grid: (hd, 2 * hkv, ring_cap), TG: (hd, 1, 1).
    const desc: ck.KernelDesc = .{
        .name = "msv_q4dflash2_pool_export_row",
        .input_names = &.{ "pool_kv", "dep", "meta" },
        .output_names = &.{"out_kv"},
        .source = SRC_DF2_POOL_EXPORT,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = pool_kv.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ pool_kv, dep, meta },
        &.{out_kv},
        &targs,
        .{ @intCast(hd), @intCast(2 * hkv), @intCast(ring_cap) },
        .{ @intCast(hd), 1, 1 },
    );
}
