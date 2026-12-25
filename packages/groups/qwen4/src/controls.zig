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
const test_operands = @import("qs_test_operands");
const ck = qs.custom_kernel;
const kg_fusion = @import("quickgroup_fusion");
const kg_nax_int8 = @import("quickgroup_nax_int8");
const fusion_gen = @import("qs_fusion_generated");
const harness = @import("harness.zig");
const sign_lut = @import("../reference/turbonax/sign_lut.zig");

pub const PROVENANCE_TSV: []const u8 = @embedFile("../reference/PROVENANCE.tsv");

// ── Verbatim embedded upstream blobs (32 files, SHA-256 checked vs PROVENANCE.tsv) ──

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
pub const SRC_TNX_GEMM: []const u8 = @embedFile("../reference/turbonax/gemm.metal");
pub const SRC_TNX_REDUCE: []const u8 = @embedFile("../reference/turbonax/reduce.metal");
pub const SRC_TNX_DECODE_NARROW: []const u8 = @embedFile("../reference/turbonax/hint8_decode_narrow.metal");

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
    .{ .local_path = "reference/turbonax/gemm.metal", .bytes = SRC_TNX_GEMM },
    .{ .local_path = "reference/turbonax/reduce.metal", .bytes = SRC_TNX_REDUCE },
    .{ .local_path = "reference/turbonax/hint8_decode_narrow.metal", .bytes = SRC_TNX_DECODE_NARROW },
    .{ .local_path = "reference/kit/router.fmt.metal", .bytes = SRC_KIT_ROUTER_FMT },
    .{ .local_path = "reference/kit/router_softmax_sum.metal", .bytes = SRC_KIT_ROUTER_SOFTMAX_SUM },
    .{ .local_path = "reference/kit/router_gate_dot.metal", .bytes = SRC_KIT_ROUTER_GATE_DOT },
    .{ .local_path = "reference/kit/router_gate_store.metal", .bytes = SRC_KIT_ROUTER_GATE_STORE },
};

/// Verifies all 29 embedded reference blobs against `PROVENANCE.tsv` once per process.
/// Called by both `ParityRunner.beginRow` and `BenchRunner.beginRow` so `-Dqs-filter` runs
/// cannot bypass provenance checks.
pub fn ensureProvenanceVerifiedOnce() !void {
    try harness.ensureGlobalProvenanceVerifiedOnce(&REF_BLOBS, PROVENANCE_TSV);
}

// ── Per-row prepared custom-kernel dispatch cache ────────────────────────────
// `ck.dispatch` runs `generateSource` + `computeShapeInfosWithHeader` over the full MSL source
// (up to 1.43 MB for `qsa.metal`) on every call. Under microbench's warm-up loop (up to 5,000
// submits per pair on fast ~4 us kernels), re-parsing 1.43 MB per submit burns tens of seconds
// of CPU per pair. Caching `(pso, shape_infos)` keyed by `(dev, cache, desc metadata,
// write_inputs, input/output dtypes+ndims, template_args)` and clearing on row boundaries
// (`beginRow`/`endRow`) keeps the exact same compiled PSO and GPU work with zero per-submit
// heap allocation or source scanning.

const MAX_CACHED_DISPATCHES: usize = 64;
const MAX_CACHED_INPUTS: usize = 32;

const CachedDispatch = struct {
    h1: u64,
    h2: u64,
    dev_raw: *anyopaque,
    cache_ptr: usize,
    pso: qs.Pipeline,
    shape_infos_len: usize,
    shape_infos: [MAX_CACHED_INPUTS]ck.ShapeInfo,
};

var dispatch_cache: [MAX_CACHED_DISPATCHES]CachedDispatch = undefined;
var dispatch_cache_len: usize = 0;

pub fn clearDispatchCache() void {
    dispatch_cache_len = 0;
}

const WyhashWriter = struct {
    hasher: *std.hash.Wyhash,
    writer: std.Io.Writer,

    fn init(hasher: *std.hash.Wyhash) WyhashWriter {
        return .{
            .hasher = hasher,
            .writer = .{
                .vtable = &.{ .drain = drain },
                .buffer = &.{},
            },
        };
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *WyhashWriter = @fieldParentPtr("writer", w);
        var total: usize = 0;
        if (w.end > 0) {
            self.hasher.update(w.buffer[0..w.end]);
            w.end = 0;
        }
        if (data.len == 0) return 0;
        for (data[0 .. data.len - 1]) |slice| {
            self.hasher.update(slice);
            total += slice.len;
        }
        const last = data[data.len - 1];
        for (0..splat) |_| {
            self.hasher.update(last);
            total += last.len;
        }
        return total;
    }
};

fn hashDispatchKey(
    seed: u64,
    dev_raw: usize,
    cache_ptr: usize,
    desc: ck.KernelDesc,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    template_args: []const ck.TemplateBinding,
) u64 {
    var h = std.hash.Wyhash.init(seed);
    const meta = [_]usize{
        dev_raw,
        cache_ptr,
        @intFromPtr(desc.source.ptr),
        desc.source.len,
        @intFromPtr(desc.header.ptr),
        desc.header.len,
        @intCast(@intFromEnum(desc.math_mode)),
        @intFromBool(desc.atomic_outputs),
        @as(usize, desc.write_inputs),
        desc.input_names.len,
        desc.output_names.len,
        inputs.len,
        outputs.len,
        template_args.len,
    };
    h.update(std.mem.asBytes(&meta));
    // Single source of truth: stream `custom_kernel.writeVariantName` into the hash so every
    // variant rule (kernel name, template args, input/output dtypes, ndim==0 scalar "s",
    // non-written elemCount() < MAX_CONSTANT_ARRAY_SIZE constant "c", and write_inputs "_w<mask>")
    // matches `ck.generateSource`.
    var hw = WyhashWriter.init(&h);
    ck.writeVariantName(&hw.writer, desc.name, inputs, outputs, template_args, desc.write_inputs) catch unreachable;
    hw.writer.flush() catch unreachable;
    h.update(&.{0x1C});
    for (desc.input_names) |n| {
        h.update(&.{0x1F});
        h.update(n);
    }
    for (desc.output_names) |n| {
        h.update(&.{0x1E});
        h.update(n);
    }
    for (inputs) |t| {
        h.update(&.{ t.ndim, @intFromBool(t.mtlBuf() != null) });
    }
    for (outputs) |t| {
        h.update(&.{t.ndim});
    }
    for (template_args) |ta| {
        h.update(&.{0x1D});
        h.update(ta.name);
    }
    return h.final();
}

pub fn dispatchKeyPairForTest(
    desc: ck.KernelDesc,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    template_args: []const ck.TemplateBinding,
) [2]u64 {
    return .{
        hashDispatchKey(0x5153_4354_4C31, 0x1000, 0x2000, desc, inputs, outputs, template_args),
        hashDispatchKey(0x9E37_79B9_7F4A, 0x1000, 0x2000, desc, inputs, outputs, template_args),
    };
}

fn lookupDispatchCache(
    h1: u64,
    h2: u64,
    dev_raw: *anyopaque,
    cache_ptr: usize,
    inputs_len: usize,
) ?*const CachedDispatch {
    for (dispatch_cache[0..dispatch_cache_len]) |*entry| {
        if (entry.h1 == h1 and entry.h2 == h2 and entry.dev_raw == dev_raw and entry.cache_ptr == cache_ptr and entry.shape_infos_len == inputs_len) {
            return entry;
        }
    }
    return null;
}

fn dispatchCached(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    desc: ck.KernelDesc,
    inputs: []const qs.Tensor,
    outputs: []const qs.Tensor,
    template_args: []const ck.TemplateBinding,
    grid_threads: [3]u32,
    tg_threads: [3]u32,
) qs.Error!void {
    const dev_raw = @intFromPtr(dev.raw);
    const cache_ptr = @intFromPtr(cache);
    const h1 = hashDispatchKey(0x5153_4354_4C31, dev_raw, cache_ptr, desc, inputs, outputs, template_args);
    const h2 = hashDispatchKey(0x9E37_79B9_7F4A, dev_raw, cache_ptr, desc, inputs, outputs, template_args);
    if (lookupDispatchCache(h1, h2, dev.raw, cache_ptr, inputs.len)) |entry| {
        return ck.dispatchPsoRwNamed(
            dev,
            cache,
            enc,
            entry.pso,
            entry.shape_infos[0..entry.shape_infos_len],
            inputs,
            outputs,
            grid_threads,
            tg_threads,
            null,
            desc.input_names,
        );
    }

    try ck.checkDeclaredWriteInputs(desc.write_inputs, desc.input_names.len);

    var gen = try ck.generateSource(allocator, desc, inputs, outputs, template_args);
    defer gen.deinit(allocator);
    const pso: qs.Pipeline = try ck.compileGenerated(dev, cache, &gen, desc.math_mode);

    if (dispatch_cache_len < MAX_CACHED_DISPATCHES and gen.shape_infos.len <= MAX_CACHED_INPUTS) {
        var entry = &dispatch_cache[dispatch_cache_len];
        entry.h1 = h1;
        entry.h2 = h2;
        entry.dev_raw = dev.raw;
        entry.cache_ptr = cache_ptr;
        entry.pso = pso;
        entry.shape_infos_len = gen.shape_infos.len;
        @memcpy(entry.shape_infos[0..gen.shape_infos.len], gen.shape_infos);
        dispatch_cache_len += 1;
    }

    return ck.dispatchPsoRwNamed(
        dev,
        cache,
        enc,
        pso,
        gen.shape_infos,
        inputs,
        outputs,
        grid_threads,
        tg_threads,
        null,
        desc.input_names,
    );
}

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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "AT", .value = .{ .dtype = attn_out.dtype } },
        .{ .name = "QT", .value = .{ .dtype = q_proj.dtype } },
        .{ .name = "ROT_T", .value = .{ .dtype = x_rot.dtype } },
        .{ .name = "H_COUNT", .value = .{ .int = h_count } },
        .{ .name = "Q_STRIDE", .value = .{ .int = q_stride } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "H_BLK", .value = .{ .int = h_blk } },
        .{ .name = "INVB", .value = .{ .int = INV_SQRT_256_BITS } },
        .{ .name = "OT", .value = .{ .dtype = x_rot.dtype } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "BM", .value = .{ .int = m } },
        .{ .name = "B_BLK", .value = .{ .int = b_blk } },
        .{ .name = "XT", .value = .{ .dtype = x_rot.dtype } },
        .{ .name = "TY", .value = .{ .dtype = y.dtype } },
    };
    try dispatchCached(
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

/// Single NAX capability guard for all MPP `matmul2d` launches in `controls.zig` (#858 D3).
fn requireNaxDevice(dev: qs.Device) qs.Error!void {
    if (!dev.info.supportsNax()) return qs.Error.UnsupportedOperation;
}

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
    try requireNaxDevice(dev);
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = y.dtype } },
    };
    try dispatchCached(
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

// ── 4. MOE-02: moeRouterTopK (kit) ───────────────────────────────────────────
// Note: unfused router GEMV (`plugins@14cc232:plugins/qwen4_hint8/src/hint8_moe.zig:L4142,L4607,L4694`
// -> `hint8_linear.zig:L1148-L1155`) dispatches `mlx_matmul` (.mlx-order) across M >= 1 and is gated
// on `#525`'s stock MLX wheel oracle (`MOE-02/gemv`).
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
            .write_inputs = 0,
        };
        const targs = [_]ck.TemplateBinding{
            .{ .name = "GK", .value = .{ .int = gate_k } },
            .{ .name = "TOUT", .value = .{ .dtype = scores_out.dtype } },
            .{ .name = "NE", .value = .{ .int = num_experts } },
            .{ .name = "NK", .value = .{ .int = topk } },
            .{ .name = "TG", .value = .{ .int = tg } },
            .{ .name = "NORM", .value = .{ .int = 1 } },
        };
        try dispatchCached(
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
            .write_inputs = 0,
        };
        const targs = [_]ck.TemplateBinding{
            .{ .name = "TOUT", .value = .{ .dtype = scores_out.dtype } },
            .{ .name = "NE", .value = .{ .int = num_experts } },
            .{ .name = "NK", .value = .{ .int = topk } },
            .{ .name = "TG", .value = .{ .int = tg } },
            .{ .name = "NORM", .value = .{ .int = 1 } },
        };
        try dispatchCached(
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
        .write_inputs = 0,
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
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "E", .value = .{ .int = e_cnt } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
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
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "K", .value = .{ .int = k } },
        .{ .name = "GROUP_SIZE", .value = .{ .int = 16 } },
        .{ .name = "TOTAL_ROWS", .value = .{ .int = total_rows } },
        .{ .name = "ROW_OFF", .value = .{ .int = 0 } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "QNORM_T", .value = .{ .dtype = q_norm.dtype } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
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
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = raw_k_all.dtype } },
        .{ .name = "RATIO", .value = .{ .int = ratio } },
        .{ .name = "D", .value = .{ .int = dim } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
    };
    try dispatchCached(allocator, dev, cache, enc, desc, &.{ wq, ws }, &.{ wq_q2, ws_q2, wb_q2 }, &.{}, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });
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
        .write_inputs = 0,
    };
    try dispatchCached(allocator, dev, cache, enc, desc, &.{ wq, ws }, &.{ wq_q4, ws_q4 }, &.{}, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "B", .value = .{ .int = b } },
        .{ .name = "H", .value = .{ .int = h } },
        .{ .name = "NEW_LEN", .value = .{ .int = new_len } },
        .{ .name = "CAP", .value = .{ .int = cap } },
        .{ .name = "D", .value = .{ .int = d } },
        .{ .name = "OFF", .value = .{ .int = offset } },
    };
    try dispatchCached(allocator, dev, cache, enc, desc, &.{src}, &.{dst}, &targs, .{ grid_x, 1, 1 }, .{ 256, 1, 1 });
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
    w: i32,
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = logits.dtype } },
        .{ .name = "V", .value = .{ .int = vocab } },
        .{ .name = "STRIDE", .value = .{ .int = stride } },
        .{ .name = "SHARDS", .value = .{ .int = shards } },
        .{ .name = "W", .value = .{ .int = w } },
        .{ .name = "MASK", .value = .{ .int = if (use_mask) 1 else 0 } },
        .{ .name = "K_CAP", .value = .{ .int = k_cap } },
    };
    try dispatchCached(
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
    w: i32,
    shards: i32,
    k_cap: i32,
    has_draft: i32,
) !void {
    const desc: ck.KernelDesc = .{
        .name = "msv_qwen4_sample_topk_merge",
        .input_names = &.{ "SHARD_VALS", "SHARD_IDS", "LPARAMS", "DRAFT_TOKS" },
        .output_names = &.{ "TOPK_IDS", "TOPK_PROBS", "ACCEPT_P" },
        .source = SRC_SAMPLE_TOPK_MERGE,
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "SHARDS", .value = .{ .int = shards } },
        .{ .name = "W", .value = .{ .int = w } },
        .{ .name = "K_CAP", .value = .{ .int = k_cap } },
        .{ .name = "HAS_DRAFT", .value = .{ .int = has_draft } },
    };
    try dispatchCached(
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
    w: i32,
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = logits.dtype } },
        .{ .name = "V", .value = .{ .int = vocab } },
        .{ .name = "STRIDE", .value = .{ .int = stride } },
        .{ .name = "SHARDS", .value = .{ .int = shards } },
        .{ .name = "W", .value = .{ .int = w } },
        .{ .name = "MASK", .value = .{ .int = if (use_mask) 1 else 0 } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = gu.dtype } },
        .{ .name = "I", .value = .{ .int = inter } },
    };
    try dispatchCached(allocator, dev, cache, enc, desc, &.{gu}, &.{act}, &targs, .{ @intCast(b_len * inter), 1, 1 }, .{ 256, 1, 1 });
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = qkv.dtype } },
        .{ .name = "HQ", .value = .{ .int = hq } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
        .{ .name = "TRAD", .value = .{ .int = 0 } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = kv_in.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
        .{ .name = "TRAD", .value = .{ .int = 0 } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = kv_in.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
        .{ .name = "TRAD", .value = .{ .int = 0 } },
    };
    try dispatchCached(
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
        .write_inputs = 1 << 1, // mutates `kv_buf` in place
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = kv_buf.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
    };
    try dispatchCached(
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
        .write_inputs = 1 << 1, // mutates `pool_kv` in place
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = pool_kv.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
        .{ .name = "RING_CAP", .value = .{ .int = ring_cap } },
    };
    try dispatchCached(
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
        .write_inputs = 1 << 1, // mutates `pool_kv` in place
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = pool_kv.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
    };
    try dispatchCached(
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
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = pool_kv.dtype } },
        .{ .name = "HKV", .value = .{ .int = hkv } },
        .{ .name = "D", .value = .{ .int = hd } },
    };
    try dispatchCached(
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

// ── FUS-4 NAX Fused GEMM Bespoke Controls & Generated DAG Candidates ─────────

fn fusionBufSlot(comptime root: kg_fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("missing fusion buffer operand: " ++ name);
    };
}

fn fusionParamsSlot(comptime root: kg_fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = kg_fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

pub const Lin04Variant = enum {
    b256f_128x64_swz3,
    b256f_64x128_swz2,
    br_64x128_swz2,
};

// ── FUS-4 LIN-04: gemmI8Block (MODE 2, MODE2_PIPE=1, WROW=0/1, SPLIT=1) ──────
// Served call sites (davidtai/plugins@14cc232):
//   - plugins/qwen4_hint8/src/model.zig:L3380 (linear projections)
//   - plugins/qwen4_hint8/src/gdn.zig:L238,L367,L2004,L2737,L2782,L3370,L3779 (GDN qkvz / out_proj)
//   - plugins/qwen4_hint8/src/mtp.zig:L14094,L14621,L20581,L21204 (Attn o_proj / MTP)
//   - plugins/qwen4_hint8/src/dflash2.zig:L5829,L6363 (DFlash2 MLP down_proj)
//   - plugins/qwen4_hint8/src/hc.zig:L1235 (HC down_proj)
// Host wrapper & tile selector (davidtai/turbonax@9392872):
//   - src/root.zig:L535-L720 (`gemmI8Block`, `gemmI8BlockImpl`, `refusalBlock`)
//   - src/tune.zig:L367-L378 (`128x64 SWZ=3` primary Qwen4 tile; `64x128 SWZ=2`; `WROW=0` B256F `xs[K/256,M] f32, ws[K/256,N] f32`; `WROW=1` B/R `xs[K/256,M] f32, ws[N] f32`)
//   - src/kernels/gemm.metal:L99-L510 (`MODE=2, MODE2_PIPE=1, ORDER2D=1, NO_DEAD_TG=1, FB=256, NSG=8`)
// Grid: (ceil(M/BM) * ceil(N/BN) * 256, 1, 1), TG: (256, 1, 1).
pub fn launchGemmI8Block(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    w: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: i32,
    n: i32,
    k: i32,
    variant: Lin04Variant,
) !void {
    try requireNaxDevice(dev);
    const bm: i32 = if (variant == .b256f_128x64_swz3) 128 else 64;
    const bn: i32 = if (variant == .b256f_128x64_swz3) 64 else 128;
    const ntgs: i32 = @divTrunc(m + bm - 1, bm) * @divTrunc(n + bn - 1, bn);
    const hdr: []const u8 = switch (variant) {
        .b256f_128x64_swz3 => SRC_TNX_MPP ++
            "\n#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define MODE2_PIPE 1\n" ++
            "#define BM 128\n#define BN 64\n#define NSG 8\n#define FB 256\n#define WROW 0\n" ++
            "#define SWZ 3\n#define ORDER2D 1\n#define NO_DEAD_TG 1\n#define SPLIT 1\n",
        .b256f_64x128_swz2 => SRC_TNX_MPP ++
            "\n#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define MODE2_PIPE 1\n" ++
            "#define BM 64\n#define BN 128\n#define NSG 8\n#define FB 256\n#define WROW 0\n" ++
            "#define SWZ 2\n#define ORDER2D 1\n#define NO_DEAD_TG 1\n#define SPLIT 1\n",
        .br_64x128_swz2 => SRC_TNX_MPP ++
            "\n#define TX int8_t\n#define TACC int32_t\n#define INT8 1\n#define MODE 2\n#define MODE2_PIPE 1\n" ++
            "#define BM 64\n#define BN 128\n#define NSG 8\n#define FB 256\n#define WROW 1\n" ++
            "#define SWZ 2\n#define ORDER2D 1\n#define NO_DEAD_TG 1\n#define SPLIT 1\n",
    };
    const kname: []const u8 = switch (variant) {
        .b256f_128x64_swz3 => "tnx_gemm_i8_b256f_128x64_swz3",
        .b256f_64x128_swz2 => "tnx_gemm_i8_b256f_64x128_swz2",
        .br_64x128_swz2 => "tnx_gemm_i8_br_64x128_swz2",
    };
    const desc: ck.KernelDesc = .{
        .name = kname,
        .input_names = &.{ "x", "w", "xs", "ws" },
        .output_names = &.{"y"},
        .source = SRC_TNX_GEMM,
        .header = hdr,
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = y.dtype } },
        .{ .name = "N", .value = .{ .int = n } },
        .{ .name = "K", .value = .{ .int = k } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ x, w, xs, ws },
        &.{y},
        &targs,
        .{ @intCast(ntgs * 256), 1, 1 },
        .{ 256, 1, 1 },
    );
}

// ── FUS-4 LIN-04 X7 Split-K=2: gemm.metal (SPLIT=2) + reduce.metal (S=2) ─────
// Served call sites (davidtai/plugins@14cc232):
//   - plugins/qwen4_hint8/src/mtp.zig:L31870 (`gemmI8BlockSplitPartials`)
//   - plugins/qwen4_hint8/src/gdn.zig:L367-L390 (`gemmI8Block` with `cfg.split > 1`)
// Host wrapper (davidtai/turbonax@9392872):
//   - src/root.zig:L556-L644 (`gemmI8BlockSplitPartials`, `gemmI8BlockImpl` -> `reduce`),
//     `part [SPLIT*M, N] f32`, `xs [K/256, M] f32`, `ws [K/256, N] f32`, `y [M, N] bf16`
//   - src/kernels/gemm.metal:L99-L510 (`SPLIT=2, TACC=float`), src/kernels/reduce.metal:L1-L21 (`S=2, INT8=0, WROW=0`)
pub fn launchGemmI8BlockSplitK2(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x: qs.Tensor,
    w: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    part: qs.Tensor,
    y: qs.Tensor,
    m: i32,
    n: i32,
    k: i32,
) !void {
    try requireNaxDevice(dev);
    const ntgs: i32 = @divTrunc(m + 63, 64) * @divTrunc(n + 127, 128) * 2;
    const desc_s1: ck.KernelDesc = .{
        .name = "tnx_gemm_i8_b256f_splitk2_s1",
        .input_names = &.{ "x", "w", "xs", "ws" },
        .output_names = &.{"y"},
        .source = SRC_TNX_GEMM,
        .header = SRC_TNX_MPP ++
            "\n#define TX int8_t\n#define TACC float\n#define INT8 1\n#define MODE 2\n#define MODE2_PIPE 1\n" ++
            "#define BM 64\n#define BN 128\n#define NSG 8\n#define FB 256\n#define WROW 0\n" ++
            "#define SWZ 2\n#define ORDER2D 1\n#define NO_DEAD_TG 1\n#define SPLIT 2\n",
        .write_inputs = 0,
    };
    const targs_s1 = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = y.dtype } },
        .{ .name = "N", .value = .{ .int = n } },
        .{ .name = "K", .value = .{ .int = k } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc_s1,
        &.{ x, w, xs, ws },
        &.{part},
        &targs_s1,
        .{ @intCast(ntgs * 256), 1, 1 },
        .{ 256, 1, 1 },
    );

    const desc_s2: ck.KernelDesc = .{
        .name = "tnx_gemm_i8_b256f_splitk2_s2",
        .input_names = &.{"part"},
        .output_names = &.{"y"},
        .source = SRC_TNX_REDUCE,
        .header = "#define TACC float\n#define INT8 0\n#define WROW 0\n",
        .write_inputs = 0,
    };
    const targs_s2 = [_]ck.TemplateBinding{
        .{ .name = "T", .value = .{ .dtype = y.dtype } },
        .{ .name = "N", .value = .{ .int = n } },
        .{ .name = "S", .value = .{ .int = 2 } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc_s2,
        &.{part},
        &.{y},
        &targs_s2,
        .{ @intCast(m * n), 1, 1 },
        .{ 256, 1, 1 },
    );
}

// ── FUS-4 LIN-02: gemmI8NarrowB256F / gemmI8NarrowB256FBlkMajorXs (NARROW_OP=1, IS_BLOCK=1, WS_BLK_MAJOR=1, 16xBN, NSG=4) ──
// Served call sites (davidtai/plugins@14cc232):
//   - plugins/qwen4_hint8/src/hint8_linear.zig:L594-L618 (`bn_n = if (n <= 2048) 32 else 64`, `nsg = 4`;
//     L605 `gemmI8NarrowB256FBlkMajorXs` `XS_BLK_MAJOR=1`, L617 `gemmI8NarrowB256F` `XS_BLK_MAJOR=0`)
//   - plugins/qwen4_hint8/src/hint8_linear.zig:L1332-L1337 (`gemmI8NarrowB256F`, `bn = 64, nsg = 4`)
//   - plugins/qwen4_hint8/src/attn.zig:L1780-L1781 (`gemmI8NarrowB256F`, `bn = bn_o, nsg = 4`)
// Host wrapper (davidtai/turbonax@9392872):
//   - src/w8a8/hint8_decode.zig:L98-L105 (`SRC_NARROW_BLK_MAJ_*`), L2645-L2662 (`gemmI8NarrowB256F`, `gemmI8NarrowB256FBlkMajorXs`)
//   - src/w8a8/hint8_decode_narrow.metal:L75-L243 (`NARROW_OP=1, IS_BLOCK=1, WS_BLK_MAJOR=1, XS_BLK_MAJOR=0|1, BN=32|64, NSG=4`)
//   - Scales: `xs [M, K/256] f32` (row-major) or `[K/256, M] f32` (`XS_BLK_MAJOR=1`), `ws [K/256, N] f32` (block-major).
// Grid: (ceil(M/16) * (N/BN) * 128, 1, 1), TG: (128, 1, 1), TG mem: 12288 B (BN=64) / 6144 B (BN=32).
pub fn launchGemmI8NarrowB256F(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    xq: qs.Tensor,
    wq: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: i32,
    n: i32,
    xs_blk_major: bool,
) !void {
    try requireNaxDevice(dev);
    const bn: i32 = if (n <= 2048) 32 else 64;
    const tm: i32 = @divTrunc(m + 15, 16);
    const tn: i32 = @divExact(n, bn);
    const hdr: []const u8 = if (xs_blk_major)
        (if (bn == 32)
            SRC_TNX_MPP ++ "\n#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define XS_BLK_MAJOR 1\n#define BN 32\n#define NSG 4\n"
        else
            SRC_TNX_MPP ++ "\n#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define XS_BLK_MAJOR 1\n#define BN 64\n#define NSG 4\n")
    else
        (if (bn == 32)
            SRC_TNX_MPP ++ "\n#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 32\n#define NSG 4\n"
        else
            SRC_TNX_MPP ++ "\n#define NARROW_OP 1\n#define IS_BLOCK 1\n#define WS_BLK_MAJOR 1\n#define BN 64\n#define NSG 4\n");
    const kname: []const u8 = if (xs_blk_major)
        (if (bn == 32) "tnx_gemm_i8_narrow_b256f_xsbm_bn32" else "tnx_gemm_i8_narrow_b256f_xsbm_bn64")
    else
        (if (bn == 32) "tnx_gemm_i8_narrow_b256f_bn32" else "tnx_gemm_i8_narrow_b256f_bn64");
    const desc: ck.KernelDesc = .{
        .name = kname,
        .input_names = &.{ "xq", "wq", "xs", "ws" },
        .output_names = &.{"y"},
        .source = SRC_TNX_DECODE_NARROW,
        .header = hdr,
        .write_inputs = 0,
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
        &.{ xq, wq, xs, ws },
        &.{y},
        &targs,
        .{ @intCast(tm * tn * 128), 1, 1 },
        .{ 128, 1, 1 },
    );
}

// ── FUS-4 MOE-11: gemmI8BlockSwigluQuant (FUSED_MOE_MODE=18, BM_T=32, BN_T=256, NSG_T=8, SGB_T=4) ──
// Served call sites (davidtai/plugins@14cc232):
//   - plugins/qwen4_hint8/src/mtp.zig:L31857-L31864 (shared expert MLP `M=512`, `INTER=1024`, `K=2048`)
//   - plugins/qwen4_hint8/src/dflash2.zig:L5827,L6361 (DFlash2 dense MLP gate/up + SwiGLU + FWHT256 + quant)
// Host wrapper (davidtai/turbonax@9392872):
//   - src/w8a8/hint8_moe_fused.zig:L1920,L8017-L8175 (`gemmI8BlockSwigluQuant`, default non-env path `FUSED_MOE_MODE=18`,
//     `BM_T=32` for `M>=32`, `BN_T=256`, `NSG_T=8`, `SGB_T=4`)
//   - src/w8a8/hint8_moe_fused.metal:L3819-L4040 (`XQ[M,K] i8`, `W_GU[2*INTER,K] i8`, `XS[K/256,M] f32`, `WS_GU[K/256,2*INTER] f32` -> `ACT_Q[M,INTER] i8`, `ACT_S[INTER/256,M] f32`)
// Grid: (ceil(M/32) * (INTER/256) * 256, 1, 1), TG: (256, 1, 1), TG mem: 8704 B.
pub fn launchGemmI8BlockSwigluQuant(
    allocator: std.mem.Allocator,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    xq: qs.Tensor,
    w_gu: qs.Tensor,
    xs: qs.Tensor,
    ws_gu: qs.Tensor,
    act_q: qs.Tensor,
    act_s: qs.Tensor,
    m: i32,
    inter: i32,
    k: i32,
) !void {
    try requireNaxDevice(dev);
    const ntgs: i32 = @divTrunc(m + 31, 32) * @divExact(inter, 256);
    const desc: ck.KernelDesc = .{
        .name = "tnx_gemm_i8_swiglu_fwht_quant",
        .input_names = &.{ "XQ", "W_GU", "XS", "WS_GU" },
        .output_names = &.{ "ACT_Q", "ACT_S" },
        .source = SRC_TNX_MOE_FUSED,
        .header = SRC_TNX_MPP ++ "\n" ++ sign_lut.SIGN_LUT_HEADER ++
            "\n#define FUSED_MOE_MODE 18\n#define BM_T 32\n#define BN_T 256\n#define NSG_T 8\n#define SGB_T 4\n",
        .write_inputs = 0,
    };
    const targs = [_]ck.TemplateBinding{
        .{ .name = "K", .value = .{ .int = k } },
        .{ .name = "INTER", .value = .{ .int = inter } },
    };
    try ck.dispatch(
        allocator,
        dev,
        cache,
        enc,
        desc,
        &.{ xq, w_gu, xs, ws_gu },
        &.{ act_q, act_s },
        &targs,
        .{ @intCast(ntgs * 256), 1, 1 },
        .{ 256, 1, 1 },
    );
}

// ── FUS-4 Single-Owner Comptime Dispatch Table (30 MatmulCore / 18 Bespoke) ──
// Decided on the 3-run median of `daf4c17` (M5 Ultra, 96/96 `bits=same` every run):
//   - `matmul_core`: single owner for every shape with 3-run median >= 0.99 (15 shapes / 30 rows).
//   - `bespoke`: single owner for every shape with 3-run median < 0.99 (9 shapes / 18 rows;
//     tracked in the `#536` follow-up issue). Zero runtime fallback between owners.
pub const KernelOwner = enum {
    matmul_core,
    bespoke,
};

pub const Fus4OwnershipEntry = struct {
    row: []const u8,
    shape_tag: []const u8,
    owner: KernelOwner,
};

pub const FUS4_OWNERSHIP = [_]Fus4OwnershipEntry{
    // LIN-02 (6 MatmulCore / 4 Bespoke)
    .{ .row = "LIN-02", .shape_tag = "gdn_qkvz", .owner = .matmul_core },
    .{ .row = "LIN-02", .shape_tag = "q_proj", .owner = .bespoke },
    .{ .row = "LIN-02", .shape_tag = "o_proj", .owner = .bespoke },
    .{ .row = "LIN-02", .shape_tag = "narrow_m24_xsbm", .owner = .matmul_core },
    .{ .row = "LIN-02", .shape_tag = "o_proj_m19_xsbm", .owner = .matmul_core },
    // LIN-03 (8 MatmulCore / 4 Bespoke)
    .{ .row = "LIN-03", .shape_tag = "qkvi_M16", .owner = .bespoke },
    .{ .row = "LIN-03", .shape_tag = "qkvi_M32", .owner = .matmul_core },
    .{ .row = "LIN-03", .shape_tag = "qkvz_M16", .owner = .bespoke },
    .{ .row = "LIN-03", .shape_tag = "qkvz_M32", .owner = .matmul_core },
    .{ .row = "LIN-03", .shape_tag = "oproj_M16", .owner = .matmul_core },
    .{ .row = "LIN-03", .shape_tag = "oproj_M32", .owner = .matmul_core },
    .{ .row = "LIN-03", .shape_tag = "tail_M19", .owner = .matmul_core },
    // LIN-04 (12 MatmulCore / 8 Bespoke)
    .{ .row = "LIN-04", .shape_tag = "gdn_qkvz_128x64", .owner = .bespoke },
    .{ .row = "LIN-04", .shape_tag = "q_proj_128x64", .owner = .matmul_core },
    .{ .row = "LIN-04", .shape_tag = "o_proj_128x64", .owner = .matmul_core },
    .{ .row = "LIN-04", .shape_tag = "tail_128x64", .owner = .matmul_core },
    .{ .row = "LIN-04", .shape_tag = "gdn_qkvz_64x128", .owner = .matmul_core },
    .{ .row = "LIN-04", .shape_tag = "tail_64x128", .owner = .matmul_core },
    .{ .row = "LIN-04", .shape_tag = "o_proj_br", .owner = .matmul_core },
    .{ .row = "LIN-04", .shape_tag = "tail_br", .owner = .bespoke },
    .{ .row = "LIN-04", .shape_tag = "o_proj_splitk2", .owner = .bespoke },
    .{ .row = "LIN-04", .shape_tag = "tail_splitk2", .owner = .bespoke },
    // MOE-11 (4 MatmulCore / 2 Bespoke)
    .{ .row = "MOE-11", .shape_tag = "shared_mlp", .owner = .bespoke },
    .{ .row = "MOE-11", .shape_tag = "dense_m64", .owner = .matmul_core },
    .{ .row = "MOE-11", .shape_tag = "tail_m77", .owner = .matmul_core },
};

pub fn fus4Owner(comptime row: []const u8, comptime shape_tag: []const u8) KernelOwner {
    return comptime blk: {
        @setEvalBranchQuota(10_000);
        for (FUS4_OWNERSHIP) |e| {
            if (std.mem.eql(u8, e.row, row) and std.mem.eql(u8, e.shape_tag, shape_tag)) {
                break :blk e.owner;
            }
        }
        @compileError("missing FUS-4 ownership entry for " ++ row ++ "/" ++ shape_tag);
    };
}

comptime {
    var mc: usize = 0;
    var bp: usize = 0;
    for (FUS4_OWNERSHIP) |e| {
        switch (e.owner) {
            .matmul_core => mc += 1,
            .bespoke => bp += 1,
        }
    }
    if (mc != 16 or bp != 9) @compileError("FUS4_OWNERSHIP must partition 25 shapes (50 rows) into 16 MatmulCore (32 rows) + 9 Bespoke (18 rows)");
}

// ── Generated DAG Fusion Candidates (`qs_fusion_generated`) ──────────────────

// Comptime proof (R1 / #520 MM-1): every generated NAX INT8 DAG candidate consumed by
// `packages/groups/qwen4` carries the single canonical `KernelGroup.nax_int8` tag and resolves
// to `MathMode.mlx_safe` via `math_mode.groupMathMode`.
comptime {
    const qwen4_candidate_ids = [_][]const u8{
        "nax_gemm_i8_narrow_m16_bn32_xsbm_bf16",
        "nax_gemm_i8_narrow_m16_bn64_xsbm_bf16",
        "nax_gemm_i8_narrow_m16_bn32_bf16",
        "nax_gemm_i8_narrow_m16_bn64_bf16",
        "nax_w8a16_b256f_bn32_ks4_bf16",
        "nax_w8a16_b256f_bf16",
        "nax_gemm_i8_b256f_128x64_bf16",
        "nax_gemm_i8_b256f_128x64_n9856_k2048_bf16",
        "nax_gemm_i8_b256f_bf16",
        "nax_gemm_i8_b256f_64x128_n12288_k2048_bf16",
        "nax_gemm_i8_br_bf16",
        "nax_gemm_i8_br_n2048_k4096_bf16",
        "nax_gemm_i8_b256f_splitk2",
        "nax_gemm_i8_swiglu_fwht_quant",
        "nax_gemm_i8_swiglu_fwht_quant_i1024_k2048",
    };
    for (qwen4_candidate_ids) |rid| {
        if (kg_nax_int8.graphs.graphGroup(rid) != .nax_int8) {
            @compileError("nax_int8 candidate graph must have KernelGroup.nax_int8: " ++ rid);
        }
    }
    const gen_groups = [_]kg_fusion.contract.KernelGroup{
        fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_group,
        fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_group,
        fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_group,
        fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_group,
        fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_group,
        fusion_gen.nax_w8a16_b256f_bf16_metal_group,
        fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_group,
        fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_group,
        fusion_gen.nax_gemm_i8_b256f_bf16_metal_group,
        fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_group,
        fusion_gen.nax_gemm_i8_br_bf16_metal_group,
        fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_group,
        fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_group,
        fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_group,
        fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_group,
        fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_group,
    };
    for (gen_groups) |grp| {
        if (grp != .nax_int8) @compileError("generated nax_int8 candidate must emit KernelGroup.nax_int8");
    }
    const gen_modes = [_]qs.MathMode{
        fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_math_mode,
        fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_math_mode,
        fusion_gen.nax_w8a16_b256f_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_br_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_math_mode,
        fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_math_mode,
        fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_math_mode,
        fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_math_mode,
        fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_math_mode,
    };
    for (gen_modes) |mm| {
        if (mm != .mlx_safe) @compileError("generated qwen4 candidate must resolve to MathMode.mlx_safe");
    }
}

pub fn validateNaxKDim(k: u32) error{InvalidNaxKDim}!void {
    return kg_fusion.contract.validateNaxBlock256K(k);
}

pub const DagRoute = enum { metal };
const DagArg = enum {
    r0,
    r1,
    r2,
    r3,
    r4,
    r5,
    r6,
    r7,
    r8,
    r9,
    r10,
    r11,
    r12,
    r13,
    r14,
    r15,
    r16,
    r17,
    r18,
    r19,
    r20,
    r21,
    r22,
    r23,
    r24,
    r25,
    w0,
    w1,
    w2,
};

fn dagContract(comptime fn_name_z: [:0]const u8) qs.op_contract.OpContract(DagArg, DagRoute, void, void) {
    const layout_rc = qs.op_contract.LayoutCap(DagRoute).initFill(.row_contiguous);
    const ro_req: qs.op_contract.ArgContract(DagRoute) = .{
        .role = .buffer_ro,
        .required = true,
        .rank = .any,
        .dtypes = .any,
        .dtype_as = null,
        .layout = layout_rc,
        .extent = .at_least,
        .in_place_with = null,
    };
    const ro_opt: qs.op_contract.ArgContract(DagRoute) = .{
        .role = .buffer_ro,
        .required = false,
        .rank = .any,
        .dtypes = .any,
        .dtype_as = null,
        .layout = layout_rc,
        .extent = .at_least,
        .in_place_with = null,
    };
    const wo_req: qs.op_contract.ArgContract(DagRoute) = .{
        .role = .buffer_wo,
        .required = true,
        .rank = .any,
        .dtypes = .any,
        .dtype_as = null,
        .layout = layout_rc,
        .extent = .at_least,
        .in_place_with = null,
    };
    const wo_opt: qs.op_contract.ArgContract(DagRoute) = .{
        .role = .buffer_wo,
        .required = false,
        .rank = .any,
        .dtypes = .any,
        .dtype_as = null,
        .layout = layout_rc,
        .extent = .at_least,
        .in_place_with = null,
    };
    var args = std.enums.EnumArray(DagArg, qs.op_contract.ArgContract(DagRoute)).initUndefined();
    for (std.enums.values(DagArg)) |a| {
        args.set(a, switch (a) {
            .r0 => ro_req,
            .w0 => wo_req,
            .w1, .w2 => wo_opt,
            else => ro_opt,
        });
    }
    return .{
        .args = args,
        .index = .initFill(.unread),
        .kernels = .init(.{ .metal = &.{fn_name_z} }),
        .dims = struct {
            fn check(_: *const qs.op_contract.Facts(DagArg), _: void) qs.op_contract.Error!qs.op_contract.Need(DagArg, void) {
                return .{ .dims = {}, .elems = .initFill(0) };
            }
        }.check,
    };
}

/// Validates operands for a single-kernel Qwen4 KGDAG launch and returns the
/// `op_contract.Validated` witness whose `.ticket()` authorizes exclusively `fn_name_z`.
pub fn validateDagKernel(
    comptime fn_name_z: [:0]const u8,
    ro: []const qs.Tensor,
    wo: []const qs.Tensor,
) qs.Error!qs.op_contract.Validated(DagRoute, void) {
    const contract = comptime dagContract(fn_name_z);
    var facts: qs.op_contract.Facts(DagArg) = .initFill(null);
    const ro_slots = [_]DagArg{
        .r0,  .r1,  .r2,  .r3,  .r4,  .r5,  .r6,  .r7,  .r8,  .r9,  .r10, .r11, .r12,
        .r13, .r14, .r15, .r16, .r17, .r18, .r19, .r20, .r21, .r22, .r23, .r24, .r25,
    };
    const wo_slots = [_]DagArg{ .w0, .w1, .w2 };
    std.debug.assert(ro.len >= 1 and ro.len <= ro_slots.len);
    std.debug.assert(wo.len >= 1 and wo.len <= wo_slots.len);
    for (ro, 0..) |t, i| facts.set(ro_slots[i], t.facts());
    for (wo, 0..) |t, i| facts.set(wo_slots[i], t.facts());
    return qs.op_contract.validate(&contract, .metal, &facts, {});
}

pub fn launchDagLin02(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    xq: qs.Tensor,
    wq: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
    xs_blk_major: bool,
) !void {
    try validateNaxKDim(k);
    try requireNaxDevice(dev);
    const g = kg_nax_int8.graphs;
    const bn: u32 = if (n <= 2048) 32 else 64;
    const ntgs: u32 = ((m + 15) / 16) * (n / bn);
    if (xs_blk_major) {
        if (bn == 32) {
            const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
            const pso = try cache.getOrCompileBundle(dev, .{
                .fn_name_z = fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_fn,
                .msl_source = fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_msl,
                .math_mode = fusion_gen.nax_gemm_i8_narrow_m16_bn32_xsbm_bf16_metal_math_mode,
            });
            const params: g.NaxGemmI8NarrowM16Bn32XsbmBf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "x_q"));
            try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "w_q"));
            try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "x_s"));
            try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "w_s"));
            try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single, "y_out"));
            try enc.setValue(g.NaxGemmI8NarrowM16Bn32XsbmBf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_xsbm_bf16.single));
            try enc.launchThreadgroups(ticket, .{ ntgs, 1, 1 }, .{ 128, 1, 1 });
        } else {
            const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
            const pso = try cache.getOrCompileBundle(dev, .{
                .fn_name_z = fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_fn,
                .msl_source = fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_msl,
                .math_mode = fusion_gen.nax_gemm_i8_narrow_m16_bn64_xsbm_bf16_metal_math_mode,
            });
            const params: g.NaxGemmI8NarrowM16Bn64XsbmBf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "x_q"));
            try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "w_q"));
            try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "x_s"));
            try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "w_s"));
            try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single, "y_out"));
            try enc.setValue(g.NaxGemmI8NarrowM16Bn64XsbmBf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_xsbm_bf16.single));
            try enc.launchThreadgroups(ticket, .{ ntgs, 1, 1 }, .{ 128, 1, 1 });
        }
    } else if (bn == 32) {
        const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_math_mode,
        });
        const params: g.NaxGemmI8NarrowM16Bn32Bf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "x_q"));
        try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "w_q"));
        try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "x_s"));
        try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "w_s"));
        try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowM16Bn32Bf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_m16_bn32_bf16.single));
        try enc.launchThreadgroups(ticket, .{ ntgs, 1, 1 }, .{ 128, 1, 1 });
    } else {
        const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_math_mode,
        });
        const params: g.NaxGemmI8NarrowM16Bn64Bf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "x_q"));
        try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "w_q"));
        try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "x_s"));
        try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "w_s"));
        try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single, "y_out"));
        try enc.setValue(g.NaxGemmI8NarrowM16Bn64Bf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_narrow_m16_bn64_bf16.single));
        try enc.launchThreadgroups(ticket, .{ ntgs, 1, 1 }, .{ 128, 1, 1 });
    }
}

pub fn launchDagLin03(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    x_rot: qs.Tensor,
    wq: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
) !void {
    try validateNaxKDim(k);
    try requireNaxDevice(dev);
    const g = kg_nax_int8.graphs;
    if (n <= 4096) {
        const ticket = (try validateDagKernel(fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_fn, &.{ x_rot, wq, ws }, &.{y})).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_w8a16_b256f_bn32_ks4_bf16_metal_math_mode,
        });
        const params: g.NaxW8a16B256fBn32Ks4Bf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(x_rot, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "x_rot"));
        try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "w_q"));
        try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "w_s"));
        try enc.setTensor(y, fusionBufSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single, "y_out"));
        try enc.setValue(g.NaxW8a16B256fBn32Ks4Bf16Params, &params, fusionParamsSlot(g.graph_nax_w8a16_b256f_bn32_ks4_bf16.single));
        try enc.launchThreadgroups(ticket, .{ (n + 31) / 32, (m + 15) / 16, 1 }, .{ 128, 1, 1 });
    } else {
        const ticket = (try validateDagKernel(fusion_gen.nax_w8a16_b256f_bf16_metal_fn, &.{ x_rot, wq, ws }, &.{y})).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.nax_w8a16_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_w8a16_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_w8a16_b256f_bf16_metal_math_mode,
        });
        const params: g.NaxW8a16B256fBf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(x_rot, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "x_rot"));
        try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "w_q"));
        try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "w_s"));
        try enc.setTensor(y, fusionBufSlot(g.graph_nax_w8a16_b256f_bf16.single, "y_out"));
        try enc.setValue(g.NaxW8a16B256fBf16Params, &params, fusionParamsSlot(g.graph_nax_w8a16_b256f_bf16.single));
        try enc.launchThreadgroups(ticket, .{ (n + 63) / 64, (m + 15) / 16, 1 }, .{ 128, 1, 1 });
    }
}

pub fn launchDagLin04(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    xq: qs.Tensor,
    wq: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
    variant: Lin04Variant,
) !void {
    try validateNaxKDim(k);
    try requireNaxDevice(dev);
    const g = kg_nax_int8.graphs;
    switch (variant) {
        .b256f_128x64_swz3 => {
            if (n == 9856 and k == 2048) {
                const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
                const pso = try cache.getOrCompileBundle(dev, .{
                    .fn_name_z = fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_fn,
                    .msl_source = fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_msl,
                    .math_mode = fusion_gen.nax_gemm_i8_b256f_128x64_n9856_k2048_bf16_metal_math_mode,
                });
                const params: g.NaxGemmI8B256f128x64N9856K2048Bf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "x_q"));
                try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "w_q"));
                try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "x_s"));
                try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "w_s"));
                try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single, "y_out"));
                try enc.setValue(g.NaxGemmI8B256f128x64N9856K2048Bf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_128x64_n9856_k2048_bf16.single));
                try enc.launchThreadgroups(ticket, .{ ((m + 127) / 128) * ((n + 63) / 64), 1, 1 }, .{ 256, 1, 1 });
            } else {
                const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
                const pso = try cache.getOrCompileBundle(dev, .{
                    .fn_name_z = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_fn,
                    .msl_source = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_msl,
                    .math_mode = fusion_gen.nax_gemm_i8_b256f_128x64_bf16_metal_math_mode,
                });
                const params: g.NaxGemmI8B256f128x64Bf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_q"));
                try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_q"));
                try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "x_s"));
                try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "w_s"));
                try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single, "y_out"));
                try enc.setValue(g.NaxGemmI8B256f128x64Bf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_128x64_bf16.single));
                try enc.launchThreadgroups(ticket, .{ ((m + 127) / 128) * ((n + 63) / 64), 1, 1 }, .{ 256, 1, 1 });
            }
        },
        .b256f_64x128_swz2 => {
            if (n == 12288 and k == 2048) {
                const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
                const pso = try cache.getOrCompileBundle(dev, .{
                    .fn_name_z = fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_fn,
                    .msl_source = fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_msl,
                    .math_mode = fusion_gen.nax_gemm_i8_b256f_64x128_n12288_k2048_bf16_metal_math_mode,
                });
                const params: g.NaxGemmI8B256f64x128N12288K2048Bf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "x_q"));
                try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "w_q"));
                try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "x_s"));
                try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "w_s"));
                try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single, "y_out"));
                try enc.setValue(g.NaxGemmI8B256f64x128N12288K2048Bf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_64x128_n12288_k2048_bf16.single));
                try enc.launchThreadgroups(ticket, .{ ((m + 63) / 64) * ((n + 127) / 128), 1, 1 }, .{ 256, 1, 1 });
            } else {
                const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
                const pso = try cache.getOrCompileBundle(dev, .{
                    .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
                    .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
                    .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
                });
                const params: g.NaxGemmI8B256fBf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_q"));
                try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_q"));
                try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "x_s"));
                try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "w_s"));
                try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_b256f_bf16.single, "y_out"));
                try enc.setValue(g.NaxGemmI8B256fBf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_b256f_bf16.single));
                try enc.launchThreadgroups(ticket, .{ ((m + 63) / 64) * ((n + 127) / 128), 1, 1 }, .{ 256, 1, 1 });
            }
        },
        .br_64x128_swz2 => {
            if (n == 2048 and k == 4096) {
                const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
                const pso = try cache.getOrCompileBundle(dev, .{
                    .fn_name_z = fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_fn,
                    .msl_source = fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_msl,
                    .math_mode = fusion_gen.nax_gemm_i8_br_n2048_k4096_bf16_metal_math_mode,
                });
                const params: g.NaxGemmI8BrN2048K4096Bf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "x_q"));
                try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "w_q"));
                try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "x_s"));
                try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "w_s"));
                try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single, "y_out"));
                try enc.setValue(g.NaxGemmI8BrN2048K4096Bf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_br_n2048_k4096_bf16.single));
                try enc.launchThreadgroups(ticket, .{ ((m + 63) / 64) * ((n + 127) / 128), 1, 1 }, .{ 256, 1, 1 });
            } else {
                const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_br_bf16_metal_fn, &.{ xq, wq, xs, ws }, &.{y})).ticket();
                const pso = try cache.getOrCompileBundle(dev, .{
                    .fn_name_z = fusion_gen.nax_gemm_i8_br_bf16_metal_fn,
                    .msl_source = fusion_gen.nax_gemm_i8_br_bf16_metal_msl,
                    .math_mode = fusion_gen.nax_gemm_i8_br_bf16_metal_math_mode,
                });
                const params: g.NaxGemmI8BrBf16Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
                try enc.bindPipeline(ticket, pso);
                try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_q"));
                try enc.setTensorReadOnly(wq, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_q"));
                try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "x_s"));
                try enc.setTensorReadOnly(ws, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "w_s"));
                try enc.setTensor(y, fusionBufSlot(g.graph_nax_gemm_i8_br_bf16.single, "y_out"));
                try enc.setValue(g.NaxGemmI8BrBf16Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_br_bf16.single));
                try enc.launchThreadgroups(ticket, .{ ((m + 63) / 64) * ((n + 127) / 128), 1, 1 }, .{ 256, 1, 1 });
            }
        },
    }
}

pub fn launchDagLin04SplitK2(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    xq: qs.Tensor,
    wq: qs.Tensor,
    xs: qs.Tensor,
    ws: qs.Tensor,
    part: qs.Tensor,
    y: qs.Tensor,
    m: u32,
    n: u32,
    k: u32,
) !void {
    try validateNaxKDim(k);
    try requireNaxDevice(dev);
    const g = kg_nax_int8.graphs;
    const s1 = g.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage1;
    const s2 = g.graph_nax_gemm_i8_b256f_splitk2.two_stage.stage2;
    const t1 = (try validateDagKernel(fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_fn, &.{ xq, wq, xs, ws }, &.{part})).ticket();
    const t2 = (try validateDagKernel(fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_fn, &.{part}, &.{y})).ticket();
    const pso1 = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_splitk2_s1_metal_math_mode,
    });
    const pso2 = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_fn,
        .msl_source = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_msl,
        .math_mode = fusion_gen.nax_gemm_i8_b256f_splitk2_s2_metal_math_mode,
    });
    const p1: g.NaxGemmI8B256fSplitK2S1Params = .{ .m_dim = m, .n_dim = n, .k_dim = k };
    const p2: g.NaxGemmI8B256fSplitK2S2Params = .{ .total_elems = m * n, .split_k = 2 };
    try enc.bindPipeline(t1, pso1);
    try enc.setTensorReadOnly(xq, fusionBufSlot(s1, "x_q"));
    try enc.setTensorReadOnly(wq, fusionBufSlot(s1, "w_q"));
    try enc.setTensorReadOnly(xs, fusionBufSlot(s1, "x_s"));
    try enc.setTensorReadOnly(ws, fusionBufSlot(s1, "w_s"));
    try enc.setTensor(part, fusionBufSlot(s1, "y_part"));
    try enc.setValue(g.NaxGemmI8B256fSplitK2S1Params, &p1, fusionParamsSlot(s1));
    try enc.launchThreadgroups(t1, .{ ((m + 63) / 64) * ((n + 127) / 128) * 2, 1, 1 }, .{ 256, 1, 1 });

    try enc.bindPipeline(t2, pso2);
    try enc.setTensorReadOnly(part, fusionBufSlot(s2, "part_in"));
    try enc.setTensor(y, fusionBufSlot(s2, "out_buf"));
    try enc.setValue(g.NaxGemmI8B256fSplitK2S2Params, &p2, fusionParamsSlot(s2));
    try enc.launchThreadgroups(t2, .{ (m * n + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}

pub fn launchDagMoe11(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    xq: qs.Tensor,
    w_gu: qs.Tensor,
    xs: qs.Tensor,
    ws_gu: qs.Tensor,
    act_q: qs.Tensor,
    act_s: qs.Tensor,
    m: u32,
    inter: u32,
    k: u32,
) !void {
    try validateNaxKDim(k);
    try kg_fusion.contract.validateNaxBlock256Inter(inter);
    try requireNaxDevice(dev);
    const g = kg_nax_int8.graphs;
    if (inter == 1024 and k == 2048) {
        const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_fn, &.{ xq, w_gu, xs, ws_gu }, &.{ act_s, act_q })).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_i1024_k2048_metal_math_mode,
        });
        const params: g.NaxGemmI8SwigluFwhtQuantI1024K2048Params = .{ .m_dim = m, .n_dim = inter, .k_dim = k, .floor_s = 1e-20 };
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "x_q"));
        try enc.setTensorReadOnly(w_gu, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "w_gu"));
        try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "x_s"));
        try enc.setTensorReadOnly(ws_gu, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "ws_gu"));
        try enc.setTensor(act_s, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "act_s"));
        try enc.setTensor(act_q, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single, "act_q"));
        try enc.setValue(g.NaxGemmI8SwigluFwhtQuantI1024K2048Params, &params, fusionParamsSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant_i1024_k2048.single));
        try enc.launchThreadgroups(ticket, .{ ((m + 31) / 32) * (inter / 256), 1, 1 }, .{ 256, 1, 1 });
    } else {
        const ticket = (try validateDagKernel(fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_fn, &.{ xq, w_gu, xs, ws_gu }, &.{ act_s, act_q })).ticket();
        const pso = try cache.getOrCompileBundle(dev, .{
            .fn_name_z = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_swiglu_fwht_quant_metal_math_mode,
        });
        const params: g.NaxGemmI8SwigluFwhtQuantParams = .{ .m_dim = m, .n_dim = inter, .k_dim = k, .floor_s = 1e-20 };
        try enc.bindPipeline(ticket, pso);
        try enc.setTensorReadOnly(xq, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_q"));
        try enc.setTensorReadOnly(w_gu, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "w_gu"));
        try enc.setTensorReadOnly(xs, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "x_s"));
        try enc.setTensorReadOnly(ws_gu, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "ws_gu"));
        try enc.setTensor(act_s, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_s"));
        try enc.setTensor(act_q, fusionBufSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single, "act_q"));
        try enc.setValue(g.NaxGemmI8SwigluFwhtQuantParams, &params, fusionParamsSlot(g.graph_nax_gemm_i8_swiglu_fwht_quant.single));
        try enc.launchThreadgroups(ticket, .{ ((m + 31) / 32) * (inter / 256), 1, 1 }, .{ 256, 1, 1 });
    }
}

test "qwen4_fus_unit: dispatchCached key distinguishes constant (<8) vs device (>=8) input variants" {
    const desc: ck.KernelDesc = .{
        .name = "probe_pos_variant",
        .input_names = &.{"pos"},
        .output_names = &.{"out"},
        .source = "out[0] = pos[0];",
    };
    const out = try harness.metadataTensor(&.{16}, .bfloat16);
    const in_scalar = try harness.metadataTensor(&.{}, .int32);
    const in_1 = try harness.metadataTensor(&.{1}, .int32);
    const in_7 = try harness.metadataTensor(&.{7}, .int32);
    const in_8 = try harness.metadataTensor(&.{8}, .int32);
    const in_16 = try harness.metadataTensor(&.{16}, .int32);

    // 1. Verify single-owner `ck.writeVariantName` matches `ck.generateSource` and emits `"s"`, `"c"`, and `""` suffixes cleanly.
    var aw_s: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw_s.deinit();
    try ck.writeVariantName(&aw_s.writer, desc.name, &.{in_scalar}, &.{out}, &.{}, 0);
    try std.testing.expectEqualStrings("qs_ck_probe_pos_variant_int32_ts_bfloat16_t", aw_s.written());

    var aw_1: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw_1.deinit();
    try ck.writeVariantName(&aw_1.writer, desc.name, &.{in_1}, &.{out}, &.{}, 0);
    try std.testing.expectEqualStrings("qs_ck_probe_pos_variant_int32_tc_bfloat16_t", aw_1.written());

    var aw_8: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw_8.deinit();
    try ck.writeVariantName(&aw_8.writer, desc.name, &.{in_8}, &.{out}, &.{}, 0);
    try std.testing.expectEqualStrings("qs_ck_probe_pos_variant_int32_t_bfloat16_t", aw_8.written());

    var gen_1 = try ck.generateSource(std.testing.allocator, desc, &.{in_1}, &.{out}, &.{});
    defer gen_1.deinit(std.testing.allocator);
    var gen_8 = try ck.generateSource(std.testing.allocator, desc, &.{in_8}, &.{out}, &.{});
    defer gen_8.deinit(std.testing.allocator);
    try std.testing.expectEqualStrings(aw_1.written(), gen_1.fn_name_z);
    try std.testing.expectEqualStrings(aw_8.written(), gen_8.fn_name_z);

    // 2. Two calls differing only in 1 element (< 8, constant) vs 8 elements (>= 8, device) MUST get different keys.
    const k_scalar = dispatchKeyPairForTest(desc, &.{in_scalar}, &.{out}, &.{});
    const k_1 = dispatchKeyPairForTest(desc, &.{in_1}, &.{out}, &.{});
    const k_7 = dispatchKeyPairForTest(desc, &.{in_7}, &.{out}, &.{});
    const k_8 = dispatchKeyPairForTest(desc, &.{in_8}, &.{out}, &.{});
    const k_16 = dispatchKeyPairForTest(desc, &.{in_16}, &.{out}, &.{});

    try std.testing.expect(!std.meta.eql(k_1, k_8));
    try std.testing.expect(!std.meta.eql(k_7, k_8));
    try std.testing.expect(!std.meta.eql(k_scalar, k_1));
    try std.testing.expectEqual(k_1, k_7);
    try std.testing.expectEqual(k_8, k_16);
}

test "qwen4_fus_unit: clearDispatchCache forces lookup miss after prior cached entry" {
    clearDispatchCache();
    defer clearDispatchCache();

    var dummy_dev: u8 = 0;
    const dev_ptr: *anyopaque = @ptrCast(&dummy_dev);
    const cache_ptr: usize = 0x2000;
    const desc: ck.KernelDesc = .{
        .name = "probe_clear_cache",
        .input_names = &.{"x"},
        .output_names = &.{"y"},
        .source = "y[0] = x[0];",
    };
    const x = try harness.metadataTensor(&.{16}, .bfloat16);
    const y = try harness.metadataTensor(&.{16}, .bfloat16);
    const h1 = hashDispatchKey(0x5153_4354_4C31, @intFromPtr(dev_ptr), cache_ptr, desc, &.{x}, &.{y}, &.{});
    const h2 = hashDispatchKey(0x9E37_79B9_7F4A, @intFromPtr(dev_ptr), cache_ptr, desc, &.{x}, &.{y}, &.{});

    try std.testing.expect(lookupDispatchCache(h1, h2, dev_ptr, cache_ptr, 1) == null);

    var entry: CachedDispatch = .{
        .h1 = h1,
        .h2 = h2,
        .dev_raw = dev_ptr,
        .cache_ptr = cache_ptr,
        .pso = undefined,
        .shape_infos_len = 1,
        .shape_infos = @splat(.{}),
    };
    dispatch_cache[0] = entry;
    dispatch_cache_len = 1;
    _ = &entry;

    try std.testing.expect(lookupDispatchCache(h1, h2, dev_ptr, cache_ptr, 1) != null);
    clearDispatchCache();
    try std.testing.expectEqual(@as(usize, 0), dispatch_cache_len);
    try std.testing.expect(lookupDispatchCache(h1, h2, dev_ptr, cache_ptr, 1) == null);
}

test "qwen4_fus_unit: (#858 N16 D3) all 10 NAX launches refuse non-NAX DeviceInfo with UnsupportedOperation and zero compiles" {
    const alloc = std.testing.allocator;
    const Spy = struct {
        var compile_calls: usize = 0;
        fn compileFail(
            _: *anyopaque,
            _: qs.KernelLanguage,
            _: []const u8,
            _: [:0]const u8,
            _: qs.MathMode,
        ) qs.Error!qs.backend.CompiledKernel {
            compile_calls += 1;
            return qs.Error.PipelineCompileFailed;
        }
    };
    Spy.compile_calls = 0;
    var vt = qs.backend.stubVTable(.metal);
    vt.kernelCompile = Spy.compileFail;

    // Non-NAX Apple10 on macOS 26.1 (must be refused by capability.naxEligible -> supportsNax() == false).
    var obs_no_nax: qs.qd_observe.QdObservation = .{
        .os_major = 26,
        .os_minor = 1,
        .has_unified_memory = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 0,
    };
    obs_no_nax.setName("Apple M5 Max");
    obs_no_nax.setArchName("applegpu_g17s");
    const info_no_nax = qs.DeviceInfo.fromMetalObservation(obs_no_nax);
    try std.testing.expect(!info_no_nax.supportsNax());

    var dummy_dev: u8 = 0;
    var dummy_enc: u8 = 0;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy_dev),
        .info = info_no_nax,
        .env = try qs.config.snapshot(),
    };
    var cache = qs.PipelineCache.init(alloc);
    defer cache.deinit();
    var enc: qs.Encoder = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy_enc),
    };

    const t_i8 = try test_operands.metadataTensor(&.{ 16, 256 }, .int8);
    const t_bf16 = try test_operands.metadataTensor(&.{ 16, 256 }, .bfloat16);
    const t_f32 = try test_operands.metadataTensor(&.{ 1, 256 }, .float32);

    // Bespoke NAX MPP launches (5):
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchGemvW8a16B256PreRotated(alloc, dev, &cache, &enc, t_bf16, t_i8, t_f32, t_bf16, 16, 256));
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchGemmI8Block(alloc, dev, &cache, &enc, t_i8, t_i8, t_f32, t_f32, t_bf16, 16, 256, 256, .b256f_128x64_swz3));
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchGemmI8BlockSplitK2(alloc, dev, &cache, &enc, t_i8, t_i8, t_f32, t_f32, t_f32, t_bf16, 16, 256, 256));
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchGemmI8NarrowB256F(alloc, dev, &cache, &enc, t_i8, t_i8, t_f32, t_f32, t_bf16, 16, 256, false));
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchGemmI8BlockSwigluQuant(alloc, dev, &cache, &enc, t_i8, t_i8, t_f32, t_f32, t_i8, t_f32, 32, 256, 256));

    // Generated DAG NAX launches (5):
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchDagLin02(dev, &cache, &enc, t_i8, t_i8, t_f32, t_f32, t_bf16, 16, 256, 256, false));
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchDagLin03(dev, &cache, &enc, t_bf16, t_i8, t_f32, t_bf16, 16, 256, 256));
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchDagLin04(dev, &cache, &enc, t_i8, t_i8, t_f32, t_f32, t_bf16, 16, 256, 256, .b256f_128x64_swz3));
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchDagLin04SplitK2(dev, &cache, &enc, t_i8, t_i8, t_f32, t_f32, t_f32, t_bf16, 16, 256, 256));
    try std.testing.expectError(qs.Error.UnsupportedOperation, launchDagMoe11(dev, &cache, &enc, t_i8, t_i8, t_f32, t_f32, t_i8, t_f32, 32, 256, 256));

    // Zero shader compilations attempted on non-NAX hardware.
    try std.testing.expectEqual(@as(usize, 0), Spy.compile_calls);
}

test "qwen4_fus_unit: validateDagKernel authorizes only its kernel and rejects RO/WO alias (#566)" {
    var buf_a: [64]u8 align(16) = @splat(0);
    var buf_b: [64]u8 align(16) = @splat(0);
    const t_ro = try (try test_operands.metadataTensor(&.{16}, .float32)).rebindBuffer(@ptrCast(&buf_a), null, 0, null);
    const t_wo = try (try test_operands.metadataTensor(&.{16}, .float32)).rebindBuffer(@ptrCast(&buf_b), null, 0, null);

    const expected_fn = fusion_gen.nax_gemm_i8_narrow_m16_bn32_bf16_metal_fn;
    const wrong_fn = fusion_gen.nax_gemm_i8_narrow_m16_bn64_bf16_metal_fn;
    const ticket = (try validateDagKernel(expected_fn, &.{t_ro}, &.{t_wo})).ticket();
    try qs.op_contract.checkBind(ticket, qs.op_contract.kernelId(expected_fn));
    try std.testing.expectError(
        qs.Error.UnvalidatedDispatch,
        qs.op_contract.checkBind(ticket, qs.op_contract.kernelId(wrong_fn)),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        validateDagKernel(expected_fn, &.{t_ro}, &.{t_ro}),
    );
}

test {
    _ = sign_lut;
}
