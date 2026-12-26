// SPDX-License-Identifier: Apache-2.0

//! Private KV-cache GPU kernel contracts and dispatchers (`#225` Lane A).
//!
//! Only `KvPool` (`packages/quickllm/src/kv_pool.zig`) calls into this module, so every KV GPU dispatch binds buffers exclusively through an active
//! `quickcache.Ledger` lease owned by `llm.Step`.

const std = @import("std");
const op_contract = @import("op_contract");
const kg_llm = @import("quickgroup_llm");
const metal_units = @import("metal_units");
const precompiled_catalog = @import("../precompiled_catalog.zig");
const kv_kernels = metal_units.kv_kernels;
const quickcache = @import("quickcache");
const types = @import("../types.zig");
const device = @import("../device.zig");
const encoder = @import("../encoder.zig");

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
    page_size: u32,
    scale: f32,
    is_causal: bool = true,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

const MetalOnlyRoute = enum(u8) {
    metal = 0,
};

fn metalOnlyRoute(dev: Device) Error!MetalOnlyRoute {
    return switch (dev.vt.kind) {
        .metal => .metal,
        else => Error.UnsupportedOperation,
    };
}

fn getGroupLlmCorePso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const u = metal_units.findDeclared(&kv_kernels.KV_CORE, fn_name_z) orelse return Error.FunctionNotFound;
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = u.source,
        .math_mode = if (dev.vt.kind == .metal) u.modes[0] else .precise,
    };
    return precompiled_catalog.compileUnitBundle(cache, dev, bundle);
}

fn getGroupLlmTranscendentalPso(dev: Device, cache: *PipelineCache, fn_name_z: [:0]const u8) Error!Pipeline {
    const u = metal_units.findDeclared(&kv_kernels.KV_TRANSCENDENTAL, fn_name_z) orelse return Error.FunctionNotFound;
    const bundle: KernelBundle = .{
        .fn_name_z = fn_name_z,
        .msl_source = u.source,
        .math_mode = if (dev.vt.kind == .metal) u.modes[0] else .precise,
    };
    return precompiled_catalog.compileUnitBundle(cache, dev, bundle);
}

// ============================================================================
// 1. Copy-on-Write Page Prefix Copy (`qs_llm_kv_cow_copy_bf16`)
// ============================================================================

const KvCowCopyArg = enum(u8) {
    k_cache = 0,
    v_cache = 1,
};

const KvCowCopyConfig = struct {
    src_page: u32,
    dst_page: u32,
    copy_tokens: u32,
    page_size: u32,
};

const KvCowCopyDims = struct {
    num_pages: u32,
    hkv: u32,
    head_dim: u32,
};

fn kvCowCopyDims(
    facts: *const op_contract.Facts(KvCowCopyArg),
    cfg: KvCowCopyConfig,
) op_contract.Error!op_contract.Need(KvCowCopyArg, KvCowCopyDims) {
    const kcf = facts.get(.k_cache) orelse return error.InvalidShape;
    const vcf = facts.get(.v_cache) orelse return error.InvalidShape;
    const num_pages = try op_contract.checkedPosDimU32(kcf.shape[0]);
    const page_size = try op_contract.checkedPosDimU32(kcf.shape[1]);
    const hkv = try op_contract.checkedPosDimU32(kcf.shape[2]);
    const head_dim = try op_contract.checkedPosDimU32(kcf.shape[3]);
    if (page_size != cfg.page_size or head_dim > kg_llm.MAX_HEAD_DIM) return error.InvalidShape;
    if (!std.mem.eql(i32, kcf.shape[0..4], vcf.shape[0..4])) return error.InvalidShape;
    if (cfg.src_page >= num_pages or cfg.dst_page >= num_pages or cfg.src_page == cfg.dst_page) {
        return error.InvalidShape;
    }
    if (cfg.copy_tokens > page_size) return error.InvalidShape;

    const elems = try op_contract.checkedElemCount(kcf);
    return .{
        .dims = .{
            .num_pages = num_pages,
            .hkv = hkv,
            .head_dim = head_dim,
        },
        .elems = .init(.{
            .k_cache = elems,
            .v_cache = elems,
        }),
    };
}

const kv_cow_copy_contract: op_contract.OpContract(
    KvCowCopyArg,
    MetalOnlyRoute,
    KvCowCopyConfig,
    KvCowCopyDims,
) = .{
    .args = .init(.{
        .k_cache = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v_cache = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_fus__llm_kv_cow_copy_bf16"},
    }),
    .dims = kvCowCopyDims,
};

pub fn dispatchCowCopy(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    k_cache: Tensor,
    v_cache: Tensor,
    cow: quickcache.CowCopy,
    page_size: u32,
) Error!void {
    const r = try metalOnlyRoute(dev);
    const cfg: KvCowCopyConfig = .{
        .src_page = cow.src_page,
        .dst_page = cow.dst_page,
        .copy_tokens = cow.copy_tokens,
        .page_size = page_size,
    };
    const facts: op_contract.Facts(KvCowCopyArg) = .init(.{
        .k_cache = k_cache.facts(),
        .v_cache = v_cache.facts(),
    });
    const v = try op_contract.validate(&kv_cow_copy_contract, r, &facts, cfg);
    if (cow.copy_tokens == 0) return;

    const params: metal_units.LlmKvCowCopyParams = .{
        .hkv_dim = v.dims.hkv,
        .head_dim = v.dims.head_dim,
        .src_page = cow.src_page,
        .dst_page = cow.dst_page,
        .copy_tokens = cow.copy_tokens,
        .page_size = page_size,
        .num_pages = v.dims.num_pages,
    };
    const pso = try getGroupLlmCorePso(dev, cache, kv_cow_copy_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(k_cache, 0);
    try enc.setTensor(v_cache, 1);
    try enc.setValue(metal_units.LlmKvCowCopyParams, &params, 2);
    try enc.launchThreadgroups(ticket, .{ v.dims.hkv, cow.copy_tokens, 1 }, .{ 32, 1, 1 });
}

// ============================================================================
// 2. Direct Paged KV Append (`qs_llm_paged_kv_append_bf16`)
// ============================================================================

const PagedAppendArg = enum(u8) {
    k_in = 0,
    v_in = 1,
    slot_mapping = 2,
    k_cache = 3,
    v_cache = 4,
};

const PagedAppendDims = struct {
    M: u32,
    hkv: u32,
    head_dim: u32,
    total_slots: u32,
};

fn pagedAppendDims(
    facts: *const op_contract.Facts(PagedAppendArg),
    _: void,
) op_contract.Error!op_contract.Need(PagedAppendArg, PagedAppendDims) {
    const kf = facts.get(.k_in) orelse return error.InvalidShape;
    const vf = facts.get(.v_in) orelse return error.InvalidShape;
    const smf = facts.get(.slot_mapping) orelse return error.InvalidShape;
    const kcf = facts.get(.k_cache) orelse return error.InvalidShape;
    const vcf = facts.get(.v_cache) orelse return error.InvalidShape;

    const M = try op_contract.checkedDimU32(kf.shape[0]);
    const hkv = try op_contract.checkedPosDimU32(kf.shape[1]);
    const head_dim = try op_contract.checkedPosDimU32(kf.shape[2]);
    if (head_dim > kg_llm.MAX_HEAD_DIM) return error.InvalidShape;
    if (!std.mem.eql(i32, kf.shape[0..3], vf.shape[0..3])) return error.InvalidShape;
    if (!std.mem.eql(i32, kcf.shape[0..4], vcf.shape[0..4])) return error.InvalidShape;

    const num_pages = try op_contract.checkedPosDimU32(kcf.shape[0]);
    const page_size = try op_contract.checkedPosDimU32(kcf.shape[1]);
    const kc_hkv = try op_contract.checkedPosDimU32(kcf.shape[2]);
    const kc_d = try op_contract.checkedPosDimU32(kcf.shape[3]);
    if (kc_hkv != hkv or kc_d != head_dim) return error.InvalidShape;

    const sm_elems = try op_contract.checkedElemCount(smf);
    if (sm_elems != M) return error.InvalidShape;

    const total_slots_u64 = try op_contract.checkedMulU64(num_pages, page_size);
    if (total_slots_u64 > op_contract.index_limit) return error.InvalidShape;

    const in_elems = try op_contract.checkedElemCount(kf);
    const cache_elems = try op_contract.checkedElemCount(kcf);
    return .{
        .dims = .{
            .M = M,
            .hkv = hkv,
            .head_dim = head_dim,
            .total_slots = @intCast(total_slots_u64),
        },
        .elems = .init(.{
            .k_in = in_elems,
            .v_in = in_elems,
            .slot_mapping = M,
            .k_cache = cache_elems,
            .v_cache = cache_elems,
        }),
    };
}

const paged_append_contract: op_contract.OpContract(
    PagedAppendArg,
    MetalOnlyRoute,
    void,
    PagedAppendDims,
) = .{
    .args = .init(.{
        .k_in = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v_in = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .slot_mapping = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k_cache = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v_cache = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_fus__llm_paged_kv_append_bf16"},
    }),
    .dims = pagedAppendDims,
};

pub fn dispatchPagedAppend(
    dev: Device,
    cache: *PipelineCache,
    enc: *Encoder,
    k_in: Tensor,
    v_in: Tensor,
    slot_mapping: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
) Error!void {
    const r = try metalOnlyRoute(dev);
    const facts: op_contract.Facts(PagedAppendArg) = .init(.{
        .k_in = k_in.facts(),
        .v_in = v_in.facts(),
        .slot_mapping = slot_mapping.facts(),
        .k_cache = k_cache.facts(),
        .v_cache = v_cache.facts(),
    });
    const v = try op_contract.validate(&paged_append_contract, r, &facts, {});
    if (v.dims.M == 0) return;

    const params: metal_units.LlmPagedAppendParams = .{
        .hkv_dim = v.dims.hkv,
        .head_dim = v.dims.head_dim,
        .m_dim = v.dims.M,
        .total_slots = v.dims.total_slots,
    };
    const pso = try getGroupLlmCorePso(dev, cache, paged_append_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(slot_mapping, 0);
    try enc.setTensor(k_in, 1);
    try enc.setTensor(v_in, 2);
    try enc.setTensor(k_cache, 3);
    try enc.setTensor(v_cache, 4);
    try enc.setValue(metal_units.LlmPagedAppendParams, &params, 5);
    try enc.launchThreadgroups(ticket, .{ v.dims.hkv, v.dims.M, 1 }, .{ 32, 1, 1 });
}

// ============================================================================
// 3. Fused QK-RMSNorm + RoPE + Paged KV Append (`qs_llm_rope_paged_kv_bf16`)
// ============================================================================

const RopePagedKvArg = enum(u8) {
    qkv = 0,
    q_norm_w = 1,
    k_norm_w = 2,
    positions = 3,
    slot_mapping = 4,
    q_out = 5,
    k_cache = 6,
    v_cache = 7,
};

const RopePagedKvDims = struct {
    M: u32,
    total_qk_heads: u32,
    total_slots: u32,
    has_norm: bool,
};

fn ropePagedKvDims(
    facts: *const op_contract.Facts(RopePagedKvArg),
    cfg: RopeConfig,
) op_contract.Error!op_contract.Need(RopePagedKvArg, RopePagedKvDims) {
    if (cfg.hq == 0 or cfg.hkv == 0 or cfg.head_dim == 0 or cfg.head_dim > kg_llm.MAX_HEAD_DIM or
        cfg.rope_dims > cfg.head_dim or (cfg.rope_dims & 1) != 0 or
        !std.math.isFinite(cfg.rope_theta) or cfg.rope_theta <= 0.0 or
        !std.math.isFinite(cfg.pos_scale) or !std.math.isFinite(cfg.eps))
    {
        return error.InvalidShape;
    }
    const total_qk_heads = std.math.add(u32, cfg.hq, cfg.hkv) catch return error.InvalidShape;
    const qnw = facts.get(.q_norm_w);
    const knw = facts.get(.k_norm_w);
    if ((qnw == null) != (knw == null)) return error.InvalidShape;
    const has_norm = (qnw != null);

    const pos_f = facts.get(.positions) orelse return error.InvalidShape;
    const sm_f = facts.get(.slot_mapping) orelse return error.InvalidShape;
    const kc_f = facts.get(.k_cache) orelse return error.InvalidShape;
    const vc_f = facts.get(.v_cache) orelse return error.InvalidShape;
    const M_u64 = try op_contract.checkedElemCount(pos_f);
    const sm_u64 = try op_contract.checkedElemCount(sm_f);
    if (sm_u64 != M_u64) return error.InvalidShape;

    const two_hkv = try op_contract.checkedMulU64(2, cfg.hkv);
    const total_heads = try op_contract.checkedAddU64(cfg.hq, two_hkv);
    const qkv_row = try op_contract.checkedMulU64(total_heads, cfg.head_dim);
    const need_qkv = try op_contract.checkedMulU64(M_u64, qkv_row);
    const q_row = try op_contract.checkedMulU64(cfg.hq, cfg.head_dim);
    const need_q = try op_contract.checkedMulU64(M_u64, q_row);

    const slot_stride = try op_contract.checkedMulU64(cfg.hkv, cfg.head_dim);
    const k_slots = (try op_contract.checkedElemCount(kc_f)) / slot_stride;
    const v_slots = (try op_contract.checkedElemCount(vc_f)) / slot_stride;
    const total_slots_u64 = @min(k_slots, v_slots);
    if (total_slots_u64 > op_contract.index_limit) return error.InvalidShape;

    return .{
        .dims = .{
            .M = @intCast(M_u64),
            .total_qk_heads = total_qk_heads,
            .total_slots = @intCast(total_slots_u64),
            .has_norm = has_norm,
        },
        .elems = .init(.{
            .qkv = need_qkv,
            .q_norm_w = cfg.head_dim,
            .k_norm_w = cfg.head_dim,
            .positions = M_u64,
            .slot_mapping = M_u64,
            .q_out = need_q,
            .k_cache = 0,
            .v_cache = 0,
        }),
    };
}

const rope_paged_kv_contract: op_contract.OpContract(
    RopePagedKvArg,
    MetalOnlyRoute,
    RopeConfig,
    RopePagedKvDims,
) = .{
    .args = .init(.{
        .qkv = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .q_norm_w = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .k_norm_w = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .positions = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .slot_mapping = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .q_out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .k_cache = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .v_cache = .{
            .role = .buffer_rw,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_fus__llm_rope_paged_kv_bf16"},
    }),
    .dims = ropePagedKvDims,
};

pub fn dispatchRopePagedAppend(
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
    const r = try metalOnlyRoute(dev);
    const facts: op_contract.Facts(RopePagedKvArg) = .init(.{
        .qkv = qkv.facts(),
        .q_norm_w = if (q_norm_w) |t| t.facts() else null,
        .k_norm_w = if (k_norm_w) |t| t.facts() else null,
        .positions = positions.facts(),
        .slot_mapping = slot_mapping.facts(),
        .q_out = q_out.facts(),
        .k_cache = k_cache.facts(),
        .v_cache = v_cache.facts(),
    });
    const v = try op_contract.validate(&rope_paged_kv_contract, r, &facts, cfg);
    if (v.dims.M == 0) return;

    const inv_freq_scale_f64: f64 = if (cfg.rope_dims > 0)
        -2.0 * std.math.log2(cfg.rope_theta) / @as(f64, @floatFromInt(cfg.rope_dims))
    else
        0.0;
    const inv_freq_scale: f32 = @floatCast(inv_freq_scale_f64);
    const inv_freq_scale_lo: f32 = @floatCast(inv_freq_scale_f64 - @as(f64, inv_freq_scale));
    const params: metal_units.LlmRopePagedKvParams = .{
        .m_dim = v.dims.M,
        .hq_dim = cfg.hq,
        .hkv_dim = cfg.hkv,
        .head_dim = cfg.head_dim,
        .rope_dims = cfg.rope_dims,
        .traditional = if (cfg.traditional) 1 else 0,
        .has_qk_norm = if (v.dims.has_norm) 1 else 0,
        .total_slots = v.dims.total_slots,
        .eps = cfg.eps,
        .inv_freq_scale = inv_freq_scale,
        .pos_scale = cfg.pos_scale,
        .inv_freq_scale_lo = inv_freq_scale_lo,
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, rope_paged_kv_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(qkv, 0);
    try enc.setTensor(q_norm_w orelse qkv, 1);
    try enc.setTensor(k_norm_w orelse qkv, 2);
    try enc.setTensor(positions, 3);
    try enc.setTensor(slot_mapping, 4);
    try enc.setTensor(q_out, 5);
    try enc.setTensor(k_cache, 6);
    try enc.setTensor(v_cache, 7);
    try enc.setValue(metal_units.LlmRopePagedKvParams, &params, 8);
    try enc.launchThreadgroups(ticket, .{ v.dims.total_qk_heads, v.dims.M, 1 }, .{ 32, 1, 1 });
}

// ============================================================================
// 4. Deterministic Paged GQA FlashAttention (`qs_llm_paged_gqa_attn_bf16`)
// ============================================================================

const PagedGqaAttnArg = enum(u8) {
    q = 0,
    k_cache = 1,
    v_cache = 2,
    block_tables = 3,
    seq_lens = 4,
    out = 5,
};

const PagedGqaAttnDims = struct {
    B: u32,
    SQ: u32,
    HQ: u32,
    HKV: u32,
    D: u32,
    num_pages: u32,
    max_pages: u32,
};

fn pagedGqaAttnDims(
    facts: *const op_contract.Facts(PagedGqaAttnArg),
    cfg: PagedAttnConfig,
) op_contract.Error!op_contract.Need(PagedGqaAttnArg, PagedGqaAttnDims) {
    if (cfg.page_size == 0 or !std.math.isFinite(cfg.scale) or !std.math.isFinite(cfg.softcap) or cfg.softcap < 0.0) {
        return error.InvalidShape;
    }
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kcf = facts.get(.k_cache) orelse return error.InvalidShape;
    const vcf = facts.get(.v_cache) orelse return error.InvalidShape;
    const btf = facts.get(.block_tables) orelse return error.InvalidShape;
    const of = facts.get(.out) orelse return error.InvalidShape;

    const B = try op_contract.checkedDimU32(qf.shape[0]);
    const SQ = try op_contract.checkedDimU32(qf.shape[1]);
    const HQ = try op_contract.checkedPosDimU32(qf.shape[2]);
    const D = try op_contract.checkedPosDimU32(qf.shape[3]);
    const num_pages = try op_contract.checkedDimU32(kcf.shape[0]);
    const HKV = try op_contract.checkedPosDimU32(kcf.shape[2]);
    const max_pages = try op_contract.checkedDimU32(btf.shape[1]);

    const page_size_i32 = std.math.cast(i32, cfg.page_size) orelse return error.InvalidShape;
    if (D > kg_llm.MAX_HEAD_DIM or (HQ % HKV) != 0) return error.InvalidShape;
    if (kcf.shape[1] != page_size_i32 or kcf.shape[3] != qf.shape[3]) return error.InvalidShape;
    if (!std.mem.eql(i32, kcf.shape[0..4], vcf.shape[0..4])) return error.InvalidShape;
    if (!std.mem.eql(i32, qf.shape[0..4], of.shape[0..4])) return error.InvalidShape;
    if (btf.shape[0] < qf.shape[0]) return error.InvalidShape;

    const q_elems = try op_contract.checkedElemCount(qf);
    const kc_elems = try op_contract.checkedElemCount(kcf);
    const bt_elems = try op_contract.checkedMulU64(B, max_pages);

    return .{
        .dims = .{
            .B = B,
            .SQ = SQ,
            .HQ = HQ,
            .HKV = HKV,
            .D = D,
            .num_pages = num_pages,
            .max_pages = max_pages,
        },
        .elems = .init(.{
            .q = q_elems,
            .k_cache = kc_elems,
            .v_cache = kc_elems,
            .block_tables = bt_elems,
            .seq_lens = B,
            .out = q_elems,
        }),
    };
}

const paged_gqa_attn_contract: op_contract.OpContract(
    PagedGqaAttnArg,
    MetalOnlyRoute,
    PagedAttnConfig,
    PagedGqaAttnDims,
) = .{
    .args = .init(.{
        .q = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .k_cache = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .v_cache = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .block_tables = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .seq_lens = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(4),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .metal = &.{"qs_fus__llm_paged_gqa_attn_bf16"},
    }),
    .dims = pagedGqaAttnDims,
};

pub fn dispatchPagedGqaAttention(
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
    const r = try metalOnlyRoute(dev);
    const facts: op_contract.Facts(PagedGqaAttnArg) = .init(.{
        .q = q.facts(),
        .k_cache = k_cache.facts(),
        .v_cache = v_cache.facts(),
        .block_tables = block_tables.facts(),
        .seq_lens = seq_lens.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&paged_gqa_attn_contract, r, &facts, cfg);
    if (v.dims.B == 0 or v.dims.SQ == 0) return;

    const params: metal_units.LlmPagedGqaAttnParams = .{
        .batch_size = v.dims.B,
        .sq_dim = v.dims.SQ,
        .hq_dim = v.dims.HQ,
        .hkv_dim = v.dims.HKV,
        .head_dim = v.dims.D,
        .is_causal = if (cfg.is_causal) 1 else 0,
        .window_size = cfg.window_size,
        .scale = cfg.scale,
        .softcap = cfg.softcap,
        .page_size = cfg.page_size,
        .max_pages = v.dims.max_pages,
        .num_pages = v.dims.num_pages,
    };
    const pso = try getGroupLlmTranscendentalPso(dev, cache, paged_gqa_attn_contract.kernels.get(v.route)[0]);
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensor(q, 0);
    try enc.setTensor(k_cache, 1);
    try enc.setTensor(v_cache, 2);
    try enc.setTensor(block_tables, 3);
    try enc.setTensor(seq_lens, 4);
    try enc.setTensor(out, 5);
    try enc.setValue(metal_units.LlmPagedGqaAttnParams, &params, 6);
    try enc.launchThreadgroups(ticket, .{ v.dims.SQ, v.dims.HQ, v.dims.B }, .{ 32, 1, 1 });
}

/// Checks that `op_contract.LEDGER_GOVERNED_KERNELS` has every kernel of `contract` with exactly the
/// ledger table slots `slots`. Returns the kernel names.
fn checkLedgerTable(comptime contract: anytype, comptime slots: []const op_contract.LedgerSlot) []const [:0]const u8 {
    var names: []const [:0]const u8 = &.{};
    for (std.enums.values(MetalOnlyRoute)) |route| {
        for (contract.kernels.get(route)) |name| {
            const entry = op_contract.ledgerGovernedKernel(op_contract.kernelId(name)) orelse
                @compileError("op_contract.LEDGER_GOVERNED_KERNELS lacks the KV kernel '" ++ name ++ "'");
            if (entry.reserved.len != slots.len) {
                @compileError("op_contract.LEDGER_GOVERNED_KERNELS has another number of slots for '" ++ name ++ "'");
            }
            for (slots) |s| {
                if (op_contract.ledgerTableRole(op_contract.kernelId(name), s.slot) != s.role) {
                    @compileError("op_contract.LEDGER_GOVERNED_KERNELS has another slot for '" ++ @tagName(s.role) ++ "' of '" ++ name ++ "'");
                }
            }
            names = names ++ &[_][:0]const u8{name};
        }
    }
    return names;
}

comptime {
    @setEvalBranchQuota(100_000);
    const owned = checkLedgerTable(kv_cow_copy_contract, &.{}) ++
        checkLedgerTable(paged_append_contract, &.{
            .{ .slot = @backingInt(PagedAppendArg.slot_mapping), .role = .slot_mapping },
        }) ++
        checkLedgerTable(rope_paged_kv_contract, &.{
            .{ .slot = @backingInt(RopePagedKvArg.slot_mapping), .role = .slot_mapping },
        }) ++
        checkLedgerTable(paged_gqa_attn_contract, &.{
            .{ .slot = @backingInt(PagedGqaAttnArg.block_tables), .role = .block_tables },
            .{ .slot = @backingInt(PagedGqaAttnArg.seq_lens), .role = .seq_lens },
        });
    for (op_contract.LEDGER_GOVERNED_KERNELS) |k| {
        for (owned) |name| {
            if (std.mem.eql(u8, k.name, name)) break;
        } else @compileError("op_contract.LEDGER_GOVERNED_KERNELS has '" ++ k.name ++ "', which src/kv/kernels.zig does not own");
    }
}

/// Test-only GPU verification of the Metal kernel defensive bounds guards inside `src/kv/kernels.zig`:
/// 1. `qs_llm_rope_paged_kv_bf16` skips negative and out-of-range `slot_mapping` entries (0-ULP exact).
/// 2. `qs_llm_paged_kv_append_bf16` skips negative and out-of-range `slot_mapping` entries (0-ULP exact).
/// 3. `qs_llm_paged_gqa_attn_bf16` skips negative and out-of-range physical page IDs without faulting.
/// Because `Ledger` never emits invalid slot/page indices, these defensive guards are exercised
/// directly inside the kernel owner rather than exposing raw paged launchers publicly.
pub fn verifyBoundsGuardsOnGpuForTest(ctx: *@import("../root.zig").Context, alloc: std.mem.Allocator) !void {
    if (comptime !@import("builtin").is_test) {
        @compileError("verifyBoundsGuardsOnGpuForTest is test-only");
    }
    const llm_ref = @import("../llm_ref.zig");
    const sentinel = types.f32ToBf16(7.0);

    var prng = std.Random.DefaultPrng.init(0x225A_9001);
    const rng = prng.random();

    // 1. qs_llm_rope_paged_kv_bf16: negative (-1) & OOB (total_slots + 5 = 21) slot_mapping skip (0-ULP).
    {
        const M: usize = 5;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 72;
        const rope_dims: u32 = 64;
        const total_slots: usize = 16;
        const row_stride = (HQ + 2 * HKV) * D;
        const pos_vals = [_]i32{ 0, 5, 13, 37, 128 };
        const slot_vals = [_]i32{ 0, -1, 4, 21, 9 };

        var qkv_buf = try ctx.allocBuffer(M * row_stride * 2);
        defer qkv_buf.deinit();
        var pos_buf = try ctx.allocBuffer(M * 4);
        defer pos_buf.deinit();
        var sm_buf = try ctx.allocBuffer(M * 4);
        defer sm_buf.deinit();
        var q_out_buf = try ctx.allocBuffer(M * HQ * D * 2);
        defer q_out_buf.deinit();
        var kc_buf = try ctx.allocBuffer(total_slots * HKV * D * 2);
        defer kc_buf.deinit();
        var vc_buf = try ctx.allocBuffer(total_slots * HKV * D * 2);
        defer vc_buf.deinit();

        const qkv_h = try alloc.alloc(u16, M * row_stride);
        defer alloc.free(qkv_h);
        for (qkv_h) |*v| v.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        try qkv_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(qkv_h));
        try pos_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&pos_vals));
        try sm_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&slot_vals));

        const init_kv = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(init_kv);
        @memset(init_kv, sentinel);

        const ref_q = try alloc.alloc(u16, M * HQ * D);
        defer alloc.free(ref_q);
        const ref_k = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(ref_k);
        const ref_v = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(ref_v);
        const got_q = try alloc.alloc(u16, M * HQ * D);
        defer alloc.free(got_q);
        const got_k = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(got_k);
        const got_v = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(got_v);

        const qkv_t = try qkv_buf.asTensor(&.{ @intCast(M), @intCast(row_stride) }, .bfloat16);
        const pos_t = try pos_buf.asTensor(&.{@intCast(M)}, .int32);
        const sm_t = try sm_buf.asTensor(&.{@intCast(M)}, .int32);
        const qo_t = try q_out_buf.asTensor(&.{ @intCast(M), @intCast(HQ), @intCast(D) }, .bfloat16);
        const kc_t = try kc_buf.asTensor(&.{ 4, 4, @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc_t = try vc_buf.asTensor(&.{ 4, 4, @intCast(HKV), @intCast(D) }, .bfloat16);

        for ([_]bool{ false, true }) |traditional| {
            try kc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(init_kv));
            try vc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(init_kv));
            @memcpy(ref_k, init_kv);
            @memcpy(ref_v, init_kv);

            try llm_ref.ropePagedKvAppend(qkv_h, null, null, &pos_vals, &slot_vals, ref_q, ref_k, ref_v, M, total_slots, .{
                .hq = HQ,
                .hkv = HKV,
                .head_dim = D,
                .rope_dims = rope_dims,
                .rope_theta = 10000.0,
                .traditional = traditional,
                .pos_scale = 1.0,
                .eps = 1e-6,
            });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try dispatchRopePagedAppend(ctx.dev, &ctx.pipelines, &enc, qkv_t, null, null, pos_t, sm_t, qo_t, kc_t, vc_t, .{
                .hq = HQ,
                .hkv = HKV,
                .head_dim = D,
                .rope_dims = rope_dims,
                .rope_theta = 10000.0,
                .traditional = traditional,
                .pos_scale = 1.0,
                .eps = 1e-6,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try q_out_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_q), 0);
            try kc_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_k), 0);
            try vc_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_v), 0);
            try std.testing.expectEqualSlices(u16, ref_q, got_q);
            try std.testing.expectEqualSlices(u16, ref_k, got_k);
            try std.testing.expectEqualSlices(u16, ref_v, got_v);
        }
    }

    // 2. qs_llm_paged_kv_append_bf16: negative (-1) & OOB (total_slots + 3 = 15) slot_mapping skip (0-ULP).
    {
        const M: usize = 4;
        const HKV: usize = 2;
        const D: usize = 64;
        const total_slots: usize = 12;
        const tok_stride = HKV * D;
        const slot_vals = [_]i32{ 1, -1, 6, 15 };

        var k_in_buf = try ctx.allocBuffer(M * tok_stride * 2);
        defer k_in_buf.deinit();
        var v_in_buf = try ctx.allocBuffer(M * tok_stride * 2);
        defer v_in_buf.deinit();
        var sm_buf = try ctx.allocBuffer(M * 4);
        defer sm_buf.deinit();
        var kc_buf = try ctx.allocBuffer(total_slots * tok_stride * 2);
        defer kc_buf.deinit();
        var vc_buf = try ctx.allocBuffer(total_slots * tok_stride * 2);
        defer vc_buf.deinit();

        const k_in_h = try alloc.alloc(u16, M * tok_stride);
        defer alloc.free(k_in_h);
        const v_in_h = try alloc.alloc(u16, M * tok_stride);
        defer alloc.free(v_in_h);
        for (k_in_h, v_in_h) |*k, *v| {
            k.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
            v.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        }
        const ref_k = try alloc.alloc(u16, total_slots * tok_stride);
        defer alloc.free(ref_k);
        const ref_v = try alloc.alloc(u16, total_slots * tok_stride);
        defer alloc.free(ref_v);
        @memset(ref_k, sentinel);
        @memset(ref_v, sentinel);

        try k_in_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(k_in_h));
        try v_in_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(v_in_h));
        try sm_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&slot_vals));
        try kc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(ref_k));
        try vc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(ref_v));

        for (slot_vals, 0..) |sl_i, ti| {
            if (sl_i >= 0 and @as(usize, @intCast(sl_i)) < total_slots) {
                const off = @as(usize, @intCast(sl_i)) * tok_stride;
                @memcpy(ref_k[off .. off + tok_stride], k_in_h[ti * tok_stride .. (ti + 1) * tok_stride]);
                @memcpy(ref_v[off .. off + tok_stride], v_in_h[ti * tok_stride .. (ti + 1) * tok_stride]);
            }
        }

        const k_in_t = try k_in_buf.asTensor(&.{ @intCast(M), @intCast(HKV), @intCast(D) }, .bfloat16);
        const v_in_t = try v_in_buf.asTensor(&.{ @intCast(M), @intCast(HKV), @intCast(D) }, .bfloat16);
        const sm_t = try sm_buf.asTensor(&.{@intCast(M)}, .int32);
        const kc_t = try kc_buf.asTensor(&.{ 3, 4, @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc_t = try vc_buf.asTensor(&.{ 3, 4, @intCast(HKV), @intCast(D) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try dispatchPagedAppend(ctx.dev, &ctx.pipelines, &enc, k_in_t, v_in_t, sm_t, kc_t, vc_t);
        enc.end();
        _ = try cb.commitAndWait();

        const got_k = try alloc.alloc(u16, total_slots * tok_stride);
        defer alloc.free(got_k);
        const got_v = try alloc.alloc(u16, total_slots * tok_stride);
        defer alloc.free(got_v);
        try kc_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_k), 0);
        try vc_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_v), 0);
        try std.testing.expectEqualSlices(u16, ref_k, got_k);
        try std.testing.expectEqualSlices(u16, ref_v, got_v);
    }

    // 3. qs_llm_paged_gqa_attn_bf16: negative (-1) & OOB (99) physical page guard in block_tables (D=128).
    {
        const B: usize = 3;
        const SQ: usize = 2;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 128;
        const page_size: usize = 4;
        const num_pages: usize = 5;
        const max_pages: usize = 3;
        const bt_vals = [_]i32{ 4, 1, 3, 0, 2, 1, 2, -1, 99 };
        const sl_vals = [_]i32{ 10, 7, 9 };

        var q_buf = try ctx.allocBuffer(B * SQ * HQ * D * 2);
        defer q_buf.deinit();
        var kc_buf = try ctx.allocBuffer(num_pages * page_size * HKV * D * 2);
        defer kc_buf.deinit();
        var vc_buf = try ctx.allocBuffer(num_pages * page_size * HKV * D * 2);
        defer vc_buf.deinit();
        var bt_buf = try ctx.allocBuffer(B * max_pages * 4);
        defer bt_buf.deinit();
        var sl_buf = try ctx.allocBuffer(B * 4);
        defer sl_buf.deinit();
        var out_buf = try ctx.allocBuffer(B * SQ * HQ * D * 2);
        defer out_buf.deinit();

        const q_h = try alloc.alloc(u16, B * SQ * HQ * D);
        defer alloc.free(q_h);
        const kc_h = try alloc.alloc(u16, num_pages * page_size * HKV * D);
        defer alloc.free(kc_h);
        const vc_h = try alloc.alloc(u16, num_pages * page_size * HKV * D);
        defer alloc.free(vc_h);
        for (q_h) |*v| v.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        for (kc_h) |*v| v.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        const page_elems = page_size * HKV * D;
        for (0..num_pages) |pg| {
            const bias: f32 = (@as(f32, @floatFromInt(pg)) - 2.0) * 1.5;
            for (0..page_elems) |k| {
                vc_h[pg * page_elems + k] = types.f32ToBf16(bias + (rng.float(f32) - 0.5) * 0.6);
            }
        }
        try q_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(q_h));
        try kc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(kc_h));
        try vc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(vc_h));
        try bt_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&bt_vals));
        try sl_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&sl_vals));

        const ref_out = try alloc.alloc(u16, B * SQ * HQ * D);
        defer alloc.free(ref_out);
        try llm_ref.pagedGqaAttention(q_h, kc_h, vc_h, &bt_vals, &sl_vals, ref_out, B, SQ, HQ, HKV, D, num_pages, max_pages, .{
            .page_size = page_size,
            .scale = 0.08838835,
            .is_causal = true,
            .window_size = 0,
            .softcap = 0.0,
        });

        const q_t = try q_buf.asTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);
        const kc_t = try kc_buf.asTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc_t = try vc_buf.asTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const bt_t = try bt_buf.asTensor(&.{ @intCast(B), @intCast(max_pages) }, .int32);
        const sl_t = try sl_buf.asTensor(&.{@intCast(B)}, .int32);
        const out_t = try out_buf.asTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try dispatchPagedGqaAttention(ctx.dev, &ctx.pipelines, &enc, q_t, kc_t, vc_t, bt_t, sl_t, out_t, .{
            .page_size = page_size,
            .scale = 0.08838835,
            .is_causal = true,
            .window_size = 0,
            .softcap = 0.0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got_out = try alloc.alloc(u16, B * SQ * HQ * D);
        defer alloc.free(got_out);
        try out_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_out), 0);

        for (ref_out, got_out) |want, got| {
            const wf = types.bf16ToF32(want);
            const gf = types.bf16ToF32(got);
            try std.testing.expect(std.math.isFinite(gf));
            try std.testing.expect(@abs(gf - wf) <= 3e-2);
        }
    }
}
