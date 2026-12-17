//! Private raw paged KV GPU kernel wrappers (Epic #225).
//!
//! NOT exported publicly (`!@hasDecl(qs.kv, "kernels")`, `!@hasDecl(qs.ext.llm, "ropePagedKvAppend")`,
//! `!@hasDecl(qs.ext.llm, "pagedGqaAttention")`). Only `src/kv/pool.zig` (invoked through
//! `qs.llm.Step` with a live ledger lease) may dispatch these kernels.

const std = @import("std");
const types = @import("../types.zig");
const device = @import("../device.zig");
const encoder = @import("../encoder.zig");
const ext_llm = @import("../ext/llm.zig");

const Error = types.Error;
const Tensor = types.Tensor;
const Device = device.Device;
const Pipeline = device.Pipeline;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const KernelBundle = device.KernelBundle;

pub const RopeConfig = struct {
    hq: u32,
    hkv: u32,
    head_dim: u32,
    rope_dims: u32,
    rope_theta: f64 = 10000.0,
    pos_scale: f32 = 1.0,
    traditional: bool = false,
    eps: f32 = 1e-6,
};

pub const PagedAttnConfig = struct {
    page_size: u32 = 0,
    scale: f32,
    is_causal: bool = true,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

const QsRopeKvParams = extern struct {
    M: u32,
    HQ: u32,
    HKV: u32,
    D: u32,
    rope_dims: u32,
    traditional: u32,
    has_qk_norm: u32,
    total_slots: u32,
    eps: f32,
    log_theta: f32,
    pos_scale: f32,
    _pad: u32 = 0,
};

const QsPagedAttnParams = extern struct {
    B: u32,
    SQ: u32,
    HQ: u32,
    HKV: u32,
    D: u32,
    page_size: u32,
    max_pages: u32,
    is_causal: u32,
    window_size: u32,
    scale: f32,
    softcap: f32,
    num_pages: u32,
};

const QsKvCopyPageParams = extern struct {
    src_page: u32,
    dst_page: u32,
    copy_tokens: u32,
    page_size: u32,
    HKV: u32,
    D: u32,
    num_pages: u32,
    _pad: u32 = 0,
};

const QsPagedKvAppendParams = extern struct {
    M: u32,
    HKV: u32,
    D: u32,
    total_slots: u32,
};

fn getKvPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = ext_llm.LLM_MSL,
        .math_mode = .precise,
    };
    return cache.getOrCompileBundle(dev, bundle);
}

pub fn copyPageBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    k_cache: Tensor,
    v_cache: Tensor,
    src_page: u32,
    dst_page: u32,
    copy_tokens: u32,
    page_size: u32,
    hkv: u32,
    head_dim: u32,
    num_pages: u32,
) Error!void {
    if (copy_tokens == 0) return;
    if (k_cache.dtype != .bfloat16 or v_cache.dtype != .bfloat16) return Error.InvalidDType;
    if (src_page >= num_pages or dst_page >= num_pages or copy_tokens > page_size) return Error.InvalidShape;

    const params: QsKvCopyPageParams = .{
        .src_page = src_page,
        .dst_page = dst_page,
        .copy_tokens = copy_tokens,
        .page_size = page_size,
        .HKV = hkv,
        .D = head_dim,
        .num_pages = num_pages,
    };
    const pso = try getKvPso(dev, cache, "qs_llm_kv_copy_page_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(k_cache, 0);
    try enc.setTensor(v_cache, 1);
    try enc.setValue(QsKvCopyPageParams, &params, 2);
    try enc.dispatchThreadgroups(.{ hkv, copy_tokens, 1 }, .{ 32, 1, 1 });
}

pub fn pagedKvAppendBf16(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    k_in: Tensor,
    v_in: Tensor,
    slot_mapping: Tensor,
    k_cache_flat: Tensor,
    v_cache_flat: Tensor,
    hkv: u32,
    head_dim: u32,
) Error!void {
    if (k_in.dtype != .bfloat16 or v_in.dtype != .bfloat16 or k_cache_flat.dtype != .bfloat16 or v_cache_flat.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (slot_mapping.dtype != .int32) return Error.InvalidDType;
    if (!k_in.isRowContiguous() or !v_in.isRowContiguous() or !k_cache_flat.isRowContiguous() or !v_cache_flat.isRowContiguous()) {
        return Error.InvalidShape;
    }
    const M: u32 = std.math.cast(u32, slot_mapping.elemCount()) orelse return Error.InvalidShape;
    if (M == 0) return;
    const need_elems = @as(usize, M) * @as(usize, hkv) * @as(usize, head_dim);
    if (k_in.elemCount() != need_elems or v_in.elemCount() != need_elems) return Error.InvalidShape;

    const slot_stride = @as(usize, hkv) * @as(usize, head_dim);
    const total_slots: u32 = std.math.cast(u32, @min(k_cache_flat.elemCount() / slot_stride, v_cache_flat.elemCount() / slot_stride)) orelse return Error.InvalidShape;

    const params: QsPagedKvAppendParams = .{
        .M = M,
        .HKV = hkv,
        .D = head_dim,
        .total_slots = total_slots,
    };
    const pso = try getKvPso(dev, cache, "qs_llm_paged_kv_append_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(k_in, 0);
    try enc.setTensor(v_in, 1);
    try enc.setTensor(slot_mapping, 2);
    try enc.setTensor(k_cache_flat, 3);
    try enc.setTensor(v_cache_flat, 4);
    try enc.setValue(QsPagedKvAppendParams, &params, 5);
    try enc.dispatchThreadgroups(.{ hkv, M, 1 }, .{ 32, 1, 1 });
}

pub fn ropePagedKvAppend(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    qkv: Tensor,
    q_norm_w: ?Tensor,
    k_norm_w: ?Tensor,
    positions: Tensor,
    slot_mapping: Tensor,
    q_out: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    cfg: RopeConfig,
) Error!void {
    if (qkv.dtype != .bfloat16 or q_out.dtype != .bfloat16 or k_cache.dtype != .bfloat16 or v_cache.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (positions.dtype != .int32 or slot_mapping.dtype != .int32) return Error.InvalidDType;
    if (!qkv.isRowContiguous() or !q_out.isRowContiguous() or !k_cache.isRowContiguous() or !v_cache.isRowContiguous()) {
        return Error.InvalidShape;
    }
    if (cfg.hq == 0 or cfg.hkv == 0 or cfg.head_dim == 0 or cfg.head_dim > 256 or
        cfg.rope_dims > cfg.head_dim or (cfg.rope_dims & 1) != 0 or cfg.rope_theta <= 0.0)
    {
        return Error.InvalidShape;
    }
    if ((q_norm_w == null) != (k_norm_w == null)) return Error.InvalidShape;
    const has_norm: bool = (q_norm_w != null and k_norm_w != null);
    if (has_norm) {
        if (q_norm_w.?.dtype != .bfloat16 or k_norm_w.?.dtype != .bfloat16) return Error.InvalidDType;
        if (q_norm_w.?.elemCount() < cfg.head_dim or k_norm_w.?.elemCount() < cfg.head_dim) return Error.InvalidShape;
    }
    const M: u32 = std.math.cast(u32, positions.elemCount()) orelse return Error.InvalidShape;
    if (M == 0) return;
    if (slot_mapping.elemCount() < M) return Error.InvalidShape;
    const need_qkv = @as(usize, M) * @as(usize, cfg.hq + 2 * cfg.hkv) * @as(usize, cfg.head_dim);
    const need_q = @as(usize, M) * @as(usize, cfg.hq) * @as(usize, cfg.head_dim);
    if (qkv.elemCount() < need_qkv or q_out.elemCount() < need_q) return Error.InvalidShape;
    if (k_cache.ndim < 3 or v_cache.ndim < 3) return Error.InvalidShape;
    const slot_stride = @as(usize, cfg.hkv) * @as(usize, cfg.head_dim);
    const k_slots = k_cache.elemCount() / slot_stride;
    const v_slots = v_cache.elemCount() / slot_stride;
    const total_slots: u32 = std.math.cast(u32, @min(k_slots, v_slots)) orelse return Error.InvalidShape;

    const params: QsRopeKvParams = .{
        .M = M,
        .HQ = cfg.hq,
        .HKV = cfg.hkv,
        .D = cfg.head_dim,
        .rope_dims = cfg.rope_dims,
        .traditional = if (cfg.traditional) 1 else 0,
        .has_qk_norm = if (has_norm) 1 else 0,
        .total_slots = total_slots,
        .eps = cfg.eps,
        .log_theta = @floatCast(@log(cfg.rope_theta)),
        .pos_scale = cfg.pos_scale,
    };
    const pso = try getKvPso(dev, cache, "qs_llm_rope_paged_kv_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(qkv, 0);
    try enc.setTensor(q_norm_w orelse qkv, 1);
    try enc.setTensor(k_norm_w orelse qkv, 2);
    try enc.setTensor(positions, 3);
    try enc.setTensor(slot_mapping, 4);
    try enc.setTensor(q_out, 5);
    try enc.setTensor(k_cache, 6);
    try enc.setTensor(v_cache, 7);
    try enc.setValue(QsRopeKvParams, &params, 8);
    try enc.dispatchThreadgroups(.{ cfg.hq + cfg.hkv, M, 1 }, .{ 32, 1, 1 });
}

pub fn pagedGqaAttention(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_tables: Tensor,
    seq_lens: Tensor,
    out: Tensor,
    cfg: PagedAttnConfig,
) Error!void {
    if (q.dtype != .bfloat16 or k_cache.dtype != .bfloat16 or v_cache.dtype != .bfloat16 or out.dtype != .bfloat16) {
        return Error.InvalidDType;
    }
    if (block_tables.dtype != .int32 or seq_lens.dtype != .int32) return Error.InvalidDType;
    if (q.ndim != 4 or out.ndim != 4 or block_tables.ndim != 2 or k_cache.ndim != 4 or v_cache.ndim != 4) return Error.InvalidShape;
    if (!q.isRowContiguous() or !k_cache.isRowContiguous() or !v_cache.isRowContiguous() or !out.isRowContiguous()) {
        return Error.InvalidShape;
    }

    const B: u32 = @intCast(q.shape[0]);
    const SQ: u32 = @intCast(q.shape[1]);
    const HQ: u32 = @intCast(q.shape[2]);
    const D: u32 = @intCast(q.shape[3]);
    const num_pages: u32 = @intCast(k_cache.shape[0]);
    const HKV: u32 = @intCast(k_cache.shape[2]);
    const max_pages: u32 = @intCast(block_tables.shape[1]);
    if (D == 0 or D > 256 or HQ == 0 or HKV == 0 or (HQ % HKV) != 0 or cfg.page_size == 0) return Error.InvalidShape;
    if (k_cache.shape[1] != @as(i32, @intCast(cfg.page_size)) or k_cache.shape[3] != q.shape[3]) return Error.InvalidShape;
    if (!std.mem.eql(i32, k_cache.shape[0..4], v_cache.shape[0..4])) return Error.InvalidShape;
    if (!std.mem.eql(i32, q.shape[0..4], out.shape[0..4])) return Error.InvalidShape;
    if (block_tables.shape[0] < q.shape[0] or seq_lens.elemCount() < B) return Error.InvalidShape;
    if (B == 0 or SQ == 0) return;

    const params: QsPagedAttnParams = .{
        .B = B,
        .SQ = SQ,
        .HQ = HQ,
        .HKV = HKV,
        .D = D,
        .page_size = cfg.page_size,
        .max_pages = max_pages,
        .is_causal = if (cfg.is_causal) 1 else 0,
        .window_size = cfg.window_size,
        .scale = cfg.scale,
        .softcap = cfg.softcap,
        .num_pages = num_pages,
    };
    const pso = try getKvPso(dev, cache, "qs_llm_paged_gqa_attn_bf16");
    enc.setPipeline(pso);
    try enc.setTensor(q, 0);
    try enc.setTensor(k_cache, 1);
    try enc.setTensor(v_cache, 2);
    try enc.setTensor(block_tables, 3);
    try enc.setTensor(seq_lens, 4);
    try enc.setTensor(out, 5);
    try enc.setValue(QsPagedAttnParams, &params, 6);
    try enc.dispatchThreadgroups(.{ SQ, HQ, B }, .{ 32, 1, 1 });
}
