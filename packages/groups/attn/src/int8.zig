// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG INT8 attention dispatchers (`packages/groups/attn/` — PR-11).
//! Covers all 10 INT8 attention graphs with fail-closed `op_contract` validation,
//! comptime ABI slot binding derived from `graphs.zig`, and live PSO occupancy/SRAM checks:
//!   - Symmetric block INT8 quantization (`AttnInt8QuantCore`: 5 `(D, ROWS, HAS_MEAN, DIVIDE)` loaders)
//!   - Per-channel V INT8 preparation (`AttnInt8VprepCore`, `D=128`)
//!   - 256-Q8 Metal 4.0 NAX SDPA (`AttnDenseNax256Q8Core`, `q8_qk_bf16_v`, `WM=4/BQ=64` & `WM=2/BQ=32`)
//!   - General Flash-INT8 Metal 4.0 NAX SDPA (`AttnFlashInt8D128Core`, `q8_qkv`, `D=128`, BF16 & FP16 stores)

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");
const op_contract = qs.op_contract;
const graphs = @import("graphs.zig");
const shared = @import("shared.zig");
const bf16 = @import("bf16.zig");

pub const TensorMeta = bf16.TensorMeta;

pub const Int8QuantLayout = enum(u8) {
    /// Per-tile / per-block symmetric INT8 Q and K with float32 scales; BF16 P@V.
    q8_qk_bf16_v,
    /// Full INT8 Q, K, and V with per-block float32 scales (Flash-INT8).
    q8_qkv,
};

pub const Int8AttnConfig = struct {
    head_dim: u32,
    block_q: u32 = 32,
    block_k: u32 = 32,
    layout: Int8QuantLayout = .q8_qk_bf16_v,

    pub fn fitsSramBudget(self: Int8AttnConfig, xchg_bytes: usize) bool {
        _ = self;
        return xchg_bytes <= shared.TGP_SRAM_LIMIT_BYTES;
    }
};

pub const SIMD_WIDTH: u32 = 32;
pub const LOG2E_F32: f32 = 1.44269504088896340736;

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    comptime {
        @setEvalBranchQuota(200_000);
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) return @intCast(b.index);
        }
        @compileError("missing Metal buffer slot '" ++ name ++ "' in graph " ++ root.id());
    }
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    comptime {
        @setEvalBranchQuota(200_000);
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        if (!abi.hasParamsBinding()) @compileError("graph has no Params binding: " ++ root.id());
        return @intCast(abi.params_buffer_index);
    }
}

fn checkPsoOccupancy(pso: qs.Pipeline, required_tg_threads: u32) qs.Error!void {
    const ew = pso.threadExecutionWidth();
    if (ew != SIMD_WIDTH) return qs.Error.UnsupportedOperation;
    if (pso.maxTotalThreadsPerThreadgroup() < required_tg_threads) return qs.Error.UnsupportedOperation;
    if (pso.staticThreadgroupMemoryLength()) |sram| {
        if (sram > shared.TGP_SRAM_LIMIT_BYTES) return qs.Error.UnsupportedOperation;
    }
}

fn layoutAll(comptime Route: type, comptime cap: op_contract.Layout) op_contract.LayoutCap(Route) {
    return comptime op_contract.LayoutCap(Route).initFill(cap);
}

// ============================================================================
// 1. Symmetric Block INT8 Quantization (`AttnInt8QuantCore`)
// ============================================================================

pub const Int8QuantVariant = enum(u8) {
    /// `D=128, ROWS=1, HAS_MEAN=false, DIVIDE=true` (Flash-INT8 Q).
    q1_d128,
    /// `D=128, ROWS=32, HAS_MEAN=true, DIVIDE=true` (Flash-INT8 smoothed K).
    k32_d128_mean,
    /// `D=256, ROWS=64, HAS_MEAN=false, DIVIDE=false` (256-Q8 Q at WM=4).
    q64_d256,
    /// `D=256, ROWS=32, HAS_MEAN=false, DIVIDE=false` (256-Q8 Q at WM=2).
    q32_d256,
    /// `D=256, ROWS=32, HAS_MEAN=true, DIVIDE=false` (256-Q8 smoothed K).
    k32_d256_mean,

    pub fn headDim(self: Int8QuantVariant) u32 {
        return switch (self) {
            .q1_d128, .k32_d128_mean => 128,
            .q64_d256, .q32_d256, .k32_d256_mean => 256,
        };
    }

    pub fn blockRows(self: Int8QuantVariant) u32 {
        return switch (self) {
            .q1_d128 => 1,
            .k32_d128_mean, .q32_d256, .k32_d256_mean => 32,
            .q64_d256 => 64,
        };
    }

    pub fn hasMean(self: Int8QuantVariant) bool {
        return switch (self) {
            .k32_d128_mean, .k32_d256_mean => true,
            .q1_d128, .q64_d256, .q32_d256 => false,
        };
    }
};

pub const Int8QuantPlan = struct {
    variant: Int8QuantVariant,
    grid_x: u32,
    sg_per_tg: u32,
    params: graphs.AttnInt8QuantParams,
};

pub fn validateInt8QuantMeta(
    variant: Int8QuantVariant,
    x: TensorMeta,
    mean: ?TensorMeta,
    q: TensorMeta,
    scales: TensorMeta,
    eps: f32,
) qs.Error!Int8QuantPlan {
    if (x.ndim != 4) return qs.Error.InvalidShape;
    if (x.dtype != .bfloat16 or q.dtype != .int8 or scales.dtype != .float32) {
        return qs.Error.InvalidDType;
    }
    if (!q.isRowContiguous() or !scales.isRowContiguous()) return qs.Error.InvalidShape;
    if (!std.math.isFinite(eps) or eps <= 0.0) return qs.Error.InvalidShape;

    const d = variant.headDim();
    const rows = variant.blockRows();
    if (x.shape[0] == 0 or x.shape[1] == 0 or x.shape[2] == 0 or x.shape[3] != d) {
        return qs.Error.InvalidShape;
    }
    if (x.shape[0] > std.math.maxInt(u32) or x.shape[1] > std.math.maxInt(u32) or x.shape[2] > std.math.maxInt(u32)) {
        return qs.Error.InvalidShape;
    }
    const B: u32 = @intCast(x.shape[0]);
    const H: u32 = @intCast(x.shape[1]);
    const L: u32 = @intCast(x.shape[2]);
    const bh: usize = @as(usize, B) * @as(usize, H);
    const nb: u32 = shared.ceilDiv(L, rows);

    if (variant.hasMean()) {
        const m = mean orelse return qs.Error.InvalidShape;
        if (m.dtype != .bfloat16) return qs.Error.InvalidDType;
        if (!m.isRowContiguous() or m.elemCount() < bh * @as(usize, d)) return qs.Error.InvalidShape;
    } else if (mean != null) {
        return qs.Error.InvalidShape;
    }

    const q_need: usize = bh * @as(usize, L) * @as(usize, d);
    const s_need: usize = bh * @as(usize, nb);
    if (q.elemCount() < q_need or scales.elemCount() < s_need) return qs.Error.InvalidShape;

    const sg_per_tg: u32 = 4;
    const total_blocks = std.math.mul(u32, @intCast(bh), nb) catch return qs.Error.InvalidShape;
    const grid_x = shared.ceilDiv(total_blocks, sg_per_tg);

    const s0 = shared.splitI64(x.strides[0]);
    const s1 = shared.splitI64(x.strides[1]);
    const s2 = shared.splitI64(x.strides[2]);
    const s3 = shared.splitI64(x.strides[3]);

    return .{
        .variant = variant,
        .grid_x = grid_x,
        .sg_per_tg = sg_per_tg,
        .params = .{
            .B = B,
            .H = H,
            .L = L,
            .sg_per_tg = sg_per_tg,
            .contig = if (x.isRowContiguous()) 1 else 0,
            .eps = eps,
            .s0_lo = s0[0],
            .s0_hi = s0[1],
            .s1_lo = s1[0],
            .s1_hi = s1[1],
            .s2_lo = s2[0],
            .s2_hi = s2[1],
            .s3_lo = s3[0],
            .s3_hi = s3[1],
        },
    };
}

const QuantRoute = enum { no_mean, with_mean };
const QUANT_ARG = enum { x, mean, q, scales };
const QuantScalars = struct {
    mean_need: u64,
    q_need: u64,
    scales_need: u64,
};
const int8_quant_contract = op_contract.OpContract(QUANT_ARG, QuantRoute, QuantScalars, void){
    .args = .init(.{
        .x = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(QuantRoute, .strided), .extent = .at_least, .in_place_with = null },
        .mean = .{ .role = .buffer_ro, .required = false, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(QuantRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .q = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = layoutAll(QuantRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .scales = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(QuantRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .index = .initFill(.unread),
    .kernels = .init(.{
        .no_mean = &.{
            fusion_gen.attn_int8_quant_q1_d128_metal_fn,
            fusion_gen.attn_int8_quant_q64_d256_metal_fn,
            fusion_gen.attn_int8_quant_q32_d256_metal_fn,
        },
        .with_mean = &.{
            fusion_gen.attn_int8_quant_k32_d128_mean_metal_fn,
            fusion_gen.attn_int8_quant_k32_d256_mean_metal_fn,
        },
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(QUANT_ARG), s: QuantScalars) op_contract.Error!op_contract.Need(QUANT_ARG, void) {
            return .{
                .dims = {},
                .elems = .init(.{
                    .x = try op_contract.checkedElemCount(facts.get(.x).?),
                    .mean = s.mean_need,
                    .q = s.q_need,
                    .scales = s.scales_need,
                }),
            };
        }
    }.check,
};

fn dispatchQuantGraph(
    comptime g: fusion.tree.Graph,
    comptime fn_z: [:0]const u8,
    comptime msl_src: []const u8,
    comptime mode: qs.MathMode,
    comptime has_mean: bool,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    x: qs.Tensor,
    mean: ?qs.Tensor,
    q: qs.Tensor,
    scales: qs.Tensor,
    plan: Int8QuantPlan,
) qs.Error!void {
    const root = g.single;
    const pso = try cache.getOrCompileBundle(dev, .{ .fn_name_z = fn_z, .msl_source = msl_src, .math_mode = mode });
    try checkPsoOccupancy(pso, plan.sg_per_tg * SIMD_WIDTH);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x"));
    if (comptime has_mean) {
        try enc.setTensorReadOnly(mean.?, comptime bufSlot(root, "mean"));
    }
    try enc.setTensor(q, comptime bufSlot(root, "q"));
    try enc.setTensor(scales, comptime bufSlot(root, "scales"));
    try enc.setValue(graphs.AttnInt8QuantParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ plan.grid_x, 1, 1 }, .{ plan.sg_per_tg * SIMD_WIDTH, 1, 1 });
}

/// Dispatch symmetric block INT8 quantization (`AttnInt8QuantCore`) over `x [B, H, L, D]` BF16.
pub fn int8BlockQuant(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    variant: Int8QuantVariant,
    x: qs.Tensor,
    mean: ?qs.Tensor,
    q: qs.Tensor,
    scales: qs.Tensor,
    eps: f32,
) qs.Error!void {
    const plan = try validateInt8QuantMeta(
        variant,
        TensorMeta.fromTensor(x),
        if (mean) |m| TensorMeta.fromTensor(m) else null,
        TensorMeta.fromTensor(q),
        TensorMeta.fromTensor(scales),
        eps,
    );
    const d: u64 = variant.headDim();
    const bh: u64 = @as(u64, plan.params.B) * @as(u64, plan.params.H);
    const nb: u64 = shared.ceilDiv(plan.params.L, variant.blockRows());
    const route: QuantRoute = if (variant.hasMean()) .with_mean else .no_mean;
    const facts: op_contract.Facts(QUANT_ARG) = .init(.{
        .x = x.facts(),
        .mean = if (mean) |m| m.facts() else null,
        .q = q.facts(),
        .scales = scales.facts(),
    });
    const val = try op_contract.validate(&int8_quant_contract, route, &facts, .{
        .mean_need = if (variant.hasMean()) bh * d else 1,
        .q_need = bh * @as(u64, plan.params.L) * d,
        .scales_need = bh * nb,
    });
    const ticket = val.ticket();

    switch (variant) {
        .q1_d128 => try dispatchQuantGraph(
            graphs.graph_attn_int8_quant_q1_d128,
            fusion_gen.attn_int8_quant_q1_d128_metal_fn,
            fusion_gen.attn_int8_quant_q1_d128_metal_msl,
            fusion_gen.attn_int8_quant_q1_d128_metal_math_mode,
            false,
            dev,
            cache,
            enc,
            ticket,
            x,
            null,
            q,
            scales,
            plan,
        ),
        .k32_d128_mean => try dispatchQuantGraph(
            graphs.graph_attn_int8_quant_k32_d128_mean,
            fusion_gen.attn_int8_quant_k32_d128_mean_metal_fn,
            fusion_gen.attn_int8_quant_k32_d128_mean_metal_msl,
            fusion_gen.attn_int8_quant_k32_d128_mean_metal_math_mode,
            true,
            dev,
            cache,
            enc,
            ticket,
            x,
            mean,
            q,
            scales,
            plan,
        ),
        .q64_d256 => try dispatchQuantGraph(
            graphs.graph_attn_int8_quant_q64_d256,
            fusion_gen.attn_int8_quant_q64_d256_metal_fn,
            fusion_gen.attn_int8_quant_q64_d256_metal_msl,
            fusion_gen.attn_int8_quant_q64_d256_metal_math_mode,
            false,
            dev,
            cache,
            enc,
            ticket,
            x,
            null,
            q,
            scales,
            plan,
        ),
        .q32_d256 => try dispatchQuantGraph(
            graphs.graph_attn_int8_quant_q32_d256,
            fusion_gen.attn_int8_quant_q32_d256_metal_fn,
            fusion_gen.attn_int8_quant_q32_d256_metal_msl,
            fusion_gen.attn_int8_quant_q32_d256_metal_math_mode,
            false,
            dev,
            cache,
            enc,
            ticket,
            x,
            null,
            q,
            scales,
            plan,
        ),
        .k32_d256_mean => try dispatchQuantGraph(
            graphs.graph_attn_int8_quant_k32_d256_mean,
            fusion_gen.attn_int8_quant_k32_d256_mean_metal_fn,
            fusion_gen.attn_int8_quant_k32_d256_mean_metal_msl,
            fusion_gen.attn_int8_quant_k32_d256_mean_metal_math_mode,
            true,
            dev,
            cache,
            enc,
            ticket,
            x,
            mean,
            q,
            scales,
            plan,
        ),
    }
}

// ============================================================================
// 2. Per-Channel V INT8 Preparation (`AttnInt8VprepCore`, `D=128`)
// ============================================================================

pub const Int8VprepPlan = struct {
    grid_x: u32,
    params: graphs.AttnInt8VprepParams,
};

pub fn validateInt8VprepMeta(v: TensorMeta, vm: TensorMeta, vi: TensorMeta) qs.Error!Int8VprepPlan {
    if (v.dtype != .bfloat16 or vm.dtype != .float32 or vi.dtype != .int8) {
        return qs.Error.InvalidDType;
    }
    if (!v.isRowContiguous() or !vm.isRowContiguous() or !vi.isRowContiguous()) {
        return qs.Error.InvalidShape;
    }
    var kvh: usize = 0;
    var seq_len: usize = 0;
    if (v.ndim == 3) {
        if (v.shape[2] != 128) return qs.Error.InvalidShape;
        kvh = v.shape[0];
        seq_len = v.shape[1];
    } else if (v.ndim == 4) {
        if (v.shape[0] != 1 or v.shape[3] != 128) return qs.Error.InvalidShape;
        kvh = v.shape[1];
        seq_len = v.shape[2];
    } else {
        return qs.Error.InvalidShape;
    }
    if (kvh == 0 or seq_len == 0 or kvh > std.math.maxInt(u32) or seq_len > std.math.maxInt(u32)) {
        return qs.Error.InvalidShape;
    }
    if (vm.elemCount() < kvh * 128 or vi.elemCount() < kvh * seq_len * 128) {
        return qs.Error.InvalidShape;
    }
    const total_rows = std.math.mul(u32, @intCast(kvh), @intCast(seq_len)) catch return qs.Error.InvalidShape;
    return .{
        .grid_x = shared.ceilDiv(total_rows, 8),
        .params = .{ .kvh = @intCast(kvh), .L = @intCast(seq_len) },
    };
}

const SingleRoute = enum { metal };
const VPREP_ARG = enum { v, vm, vi };
const VprepScalars = struct {
    kvh: u64,
    seq_len: u64,
};
const int8_vprep_contract = op_contract.OpContract(VPREP_ARG, SingleRoute, VprepScalars, void){
    .args = .init(.{
        .v = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .vm = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .vi = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .index = .initFill(.unread),
    .kernels = .init(.{ .metal = &.{fusion_gen.attn_int8_vprep_d128_metal_fn} }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(VPREP_ARG), s: VprepScalars) op_contract.Error!op_contract.Need(VPREP_ARG, void) {
            return .{
                .dims = {},
                .elems = .init(.{
                    .v = s.kvh * s.seq_len * 128,
                    .vm = s.kvh * 128,
                    .vi = s.kvh * s.seq_len * 128,
                }),
            };
        }
    }.check,
};

/// Dispatch per-channel INT8 V preparation (`AttnInt8VprepCore`, `D=128`).
pub fn int8VprepD128(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    v: qs.Tensor,
    vm: qs.Tensor,
    vi: qs.Tensor,
) qs.Error!void {
    const plan = try validateInt8VprepMeta(
        TensorMeta.fromTensor(v),
        TensorMeta.fromTensor(vm),
        TensorMeta.fromTensor(vi),
    );
    const facts: op_contract.Facts(VPREP_ARG) = .init(.{
        .v = v.facts(),
        .vm = vm.facts(),
        .vi = vi.facts(),
    });
    const val = try op_contract.validate(&int8_vprep_contract, .metal, &facts, .{
        .kvh = plan.params.kvh,
        .seq_len = plan.params.L,
    });
    const ticket = val.ticket();
    const root = graphs.graph_attn_int8_vprep_d128.single;
    const pso = try cache.getOrCompileBundle(dev, .{
        .fn_name_z = fusion_gen.attn_int8_vprep_d128_metal_fn,
        .msl_source = fusion_gen.attn_int8_vprep_d128_metal_msl,
        .math_mode = fusion_gen.attn_int8_vprep_d128_metal_math_mode,
    });
    try checkPsoOccupancy(pso, 256);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(vm, comptime bufSlot(root, "vm"));
    try enc.setTensor(vi, comptime bufSlot(root, "vi"));
    try enc.setValue(graphs.AttnInt8VprepParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ plan.grid_x, 1, 1 }, .{ 256, 1, 1 });
}

// ============================================================================
// 3. 256-Q8 Metal 4.0 NAX SDPA (`AttnDenseNax256Q8Core`, `q8_qk_bf16_v`)
// ============================================================================

pub const DenseNax256Q8Opts = struct {
    scale: f32,
    causal: bool = true,
    window: u32 = 0,
    sinks: ?qs.Tensor = null,
    /// Query tile warp multiplier: `4` (`BQ=64, TG=256, 16 KiB SMEM`) or `2` (`BQ=32, TG=128, 8 KiB SMEM`).
    wm: u32 = 4,
    kb_begin: u32 = 0,
    kb_end: ?u32 = null,
    first_pass: bool = true,
    last_pass: bool = true,
    state_in: ?qs.Tensor = null,
    state_out: ?qs.Tensor = null,
};

pub const DenseNax256Q8Plan = struct {
    wm: u32,
    nq: u32,
    h: u32,
    b: u32,
    tg_threads: u32,
    state_needed: u64,
    params: graphs.AttnDenseNax256Q8Params,
};

pub fn validateDenseNax256Q8Meta(
    qi: TensorMeta,
    ki: TensorMeta,
    qs_meta: TensorMeta,
    ks_meta: TensorMeta,
    v: TensorMeta,
    out: TensorMeta,
    sinks: ?TensorMeta,
    state_in: ?TensorMeta,
    state_out: ?TensorMeta,
    scale: f32,
    causal: bool,
    window: u32,
    wm: u32,
    kb_begin: u32,
    kb_end_opt: ?u32,
    first_pass: bool,
    last_pass: bool,
) qs.Error!DenseNax256Q8Plan {
    if (wm != 2 and wm != 4) return qs.Error.UnsupportedOperation;
    if (qi.ndim != 4 or ki.ndim != 4 or v.ndim != 4 or out.ndim != 4) return qs.Error.InvalidShape;
    if (qi.dtype != .int8 or ki.dtype != .int8 or qs_meta.dtype != .float32 or ks_meta.dtype != .float32 or
        v.dtype != .bfloat16 or out.dtype != .bfloat16)
    {
        return qs.Error.InvalidDType;
    }
    if (!qi.isRowContiguous() or !ki.isRowContiguous() or !qs_meta.isRowContiguous() or !ks_meta.isRowContiguous()) {
        return qs.Error.InvalidShape;
    }
    if (v.strides[3] != 1 or out.strides[3] != 1) return qs.Error.InvalidShape;
    if (qi.shape[3] != 256 or ki.shape[3] != 256 or v.shape[3] != 256 or out.shape[3] != 256) {
        return qs.Error.InvalidShape;
    }
    if (qi.shape[0] == 0 or qi.shape[1] == 0 or ki.shape[1] == 0 or qi.shape[2] == 0 or ki.shape[2] == 0) {
        return qs.Error.InvalidShape;
    }
    if (qi.shape[0] > std.math.maxInt(i32) or qi.shape[1] > std.math.maxInt(i32) or
        qi.shape[2] > std.math.maxInt(i32) or ki.shape[2] > std.math.maxInt(i32))
    {
        return qs.Error.InvalidShape;
    }
    const B: u32 = @intCast(qi.shape[0]);
    const H: u32 = @intCast(qi.shape[1]);
    const qL: u32 = @intCast(qi.shape[2]);
    const HKV: u32 = @intCast(ki.shape[1]);
    const kL: u32 = @intCast(ki.shape[2]);
    if (H % HKV != 0) return qs.Error.InvalidShape;
    if (ki.shape[0] != B or v.shape[0] != B or v.shape[1] != HKV or v.shape[2] != kL) {
        return qs.Error.InvalidShape;
    }
    if (out.shape[0] != B or out.shape[1] != H or out.shape[2] != qL) {
        return qs.Error.InvalidShape;
    }
    if (causal and kL < qL) return qs.Error.InvalidShape;
    if (window > 0 and !causal) return qs.Error.InvalidShape;
    if (sinks) |sk| {
        if (sk.dtype != .bfloat16) return qs.Error.InvalidDType;
        if (!sk.isRowContiguous() or sk.elemCount() < H) return qs.Error.InvalidShape;
    }

    const bq: u32 = 16 * wm;
    const nq: u32 = shared.ceilDiv(qL, bq);
    const nq_aligned: u32 = qL / bq;
    const nk: u32 = shared.ceilDiv(kL, shared.DENSE_BK);
    const nk_aligned: u32 = kL / shared.DENSE_BK;
    const kb_end: u32 = kb_end_opt orelse nk;
    if (kb_begin > kb_end or kb_end > nk) return qs.Error.InvalidShape;

    if (qs_meta.elemCount() < @as(usize, B) * @as(usize, H) * @as(usize, nq)) return qs.Error.InvalidShape;
    if (ks_meta.elemCount() < @as(usize, B) * @as(usize, HKV) * @as(usize, nk)) return qs.Error.InvalidShape;

    const state_needed: u64 = @as(u64, B) * @as(u64, H) * @as(u64, nq) * @as(u64, bq) * 258;
    if (!first_pass) {
        const si = state_in orelse return qs.Error.InvalidShape;
        if (si.dtype != .float32) return qs.Error.InvalidDType;
        if (!si.isRowContiguous() or si.elemCount() < state_needed) return qs.Error.InvalidShape;
    }
    if (!last_pass) {
        const so = state_out orelse return qs.Error.InvalidShape;
        if (so.dtype != .float32) return qs.Error.InvalidDType;
        if (!so.isRowContiguous() or so.elemCount() < state_needed) return qs.Error.InvalidShape;
    }

    var flags: u32 = 0;
    if (causal) flags |= shared.DenseNaxFlags.CAUSAL;
    if (sinks != null) flags |= shared.DenseNaxFlags.HAS_SINKS;
    if (first_pass) flags |= shared.DenseNaxFlags.FIRST_PASS;
    if (last_pass) flags |= shared.DenseNaxFlags.LAST_PASS;
    if (qL % bq == 0) flags |= shared.DenseNaxFlags.ALIGN_Q;
    if (kL % shared.DENSE_BK == 0) flags |= shared.DenseNaxFlags.ALIGN_K;

    const v0 = shared.splitI64(v.strides[0]);
    const v1 = shared.splitI64(v.strides[1]);
    const v2 = shared.splitI64(v.strides[2]);
    const o0 = shared.splitI64(out.strides[0]);
    const o1 = shared.splitI64(out.strides[1]);
    const o2 = shared.splitI64(out.strides[2]);

    return .{
        .wm = wm,
        .nq = nq,
        .h = H,
        .b = B,
        .tg_threads = wm * 2 * SIMD_WIDTH,
        .state_needed = state_needed,
        .params = .{
            .B = @intCast(B),
            .H = @intCast(H),
            .qL = @intCast(qL),
            .kL = @intCast(kL),
            .gqa_factor = @intCast(H / HKV),
            .scale = scale,
            .NQ = @intCast(nq),
            .NK = @intCast(nk),
            .NQ_aligned = @intCast(nq_aligned),
            .NK_aligned = @intCast(nk_aligned),
            .qL_rem = @intCast(qL - nq_aligned * bq),
            .kL_rem = @intCast(kL - nk_aligned * shared.DENSE_BK),
            .qL_off = @as(i32, @intCast(kL)) - @as(i32, @intCast(qL)),
            .kb_begin = @intCast(kb_begin),
            .kb_end = @intCast(kb_end),
            .window = @intCast(window),
            .flags = flags,
            .v_str0_lo = v0[0],
            .v_str0_hi = v0[1],
            .v_str1_lo = v1[0],
            .v_str1_hi = v1[1],
            .v_str2_lo = v2[0],
            .v_str2_hi = v2[1],
            .o_str0_lo = o0[0],
            .o_str0_hi = o0[1],
            .o_str1_lo = o1[0],
            .o_str1_hi = o1[1],
            .o_str2_lo = o2[0],
            .o_str2_hi = o2[1],
        },
    };
}

const Q256_ARG = enum { qi, ki, qs_buf, ks_buf, v, sinks, state_in, out, state_out };
const Q256Scalars = struct {
    h: u32,
    qs_need: u64,
    ks_need: u64,
    state_needed: u64,
};
const dense_256q8_contract = op_contract.OpContract(Q256_ARG, SingleRoute, Q256Scalars, void){
    .args = .init(.{
        .qi = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .ki = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .qs_buf = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .ks_buf = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .v = .{ .role = .buffer_ro, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .sinks = .{ .role = .buffer_ro, .required = false, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .state_in = .{ .role = .buffer_ro, .required = false, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = op_contract.Rank.exact(4), .dtypes = op_contract.DTypeSet.only(.bfloat16), .dtype_as = null, .layout = layoutAll(SingleRoute, .inner_unit), .extent = .at_least, .in_place_with = null },
        .state_out = .{ .role = .buffer_rw, .required = false, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(SingleRoute, .row_contiguous), .extent = .at_least, .in_place_with = @intFromEnum(Q256_ARG.state_in) },
    }),
    .index = .initFill(.unread),
    .kernels = .init(.{
        .metal = &.{
            fusion_gen.attn_dense_nax_256q8_wm4_bf16_metal_fn,
            fusion_gen.attn_dense_nax_256q8_wm2_bf16_metal_fn,
        },
    }),
    .dims = struct {
        fn check(facts: *const op_contract.Facts(Q256_ARG), s: Q256Scalars) op_contract.Error!op_contract.Need(Q256_ARG, void) {
            return .{
                .dims = {},
                .elems = .init(.{
                    .qi = try op_contract.checkedElemCount(facts.get(.qi).?),
                    .ki = try op_contract.checkedElemCount(facts.get(.ki).?),
                    .qs_buf = s.qs_need,
                    .ks_buf = s.ks_need,
                    .v = try op_contract.checkedElemCount(facts.get(.v).?),
                    .sinks = s.h,
                    .state_in = s.state_needed,
                    .out = try op_contract.checkedElemCount(facts.get(.out).?),
                    .state_out = s.state_needed,
                }),
            };
        }
    }.check,
};

fn dispatch256Q8Graph(
    comptime g: fusion.tree.Graph,
    comptime fn_z: [:0]const u8,
    comptime msl_src: []const u8,
    comptime mode: qs.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    qi: qs.Tensor,
    ki: qs.Tensor,
    qs_buf: qs.Tensor,
    ks_buf: qs.Tensor,
    v: qs.Tensor,
    out: qs.Tensor,
    opts: DenseNax256Q8Opts,
    plan: DenseNax256Q8Plan,
) qs.Error!void {
    const root = g.single;
    const pso = try cache.getOrCompileBundle(dev, .{ .fn_name_z = fn_z, .msl_source = msl_src, .math_mode = mode });
    try checkPsoOccupancy(pso, plan.tg_threads);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(qi, comptime bufSlot(root, "qi"));
    try enc.setTensorReadOnly(ki, comptime bufSlot(root, "ki"));
    try enc.setTensorReadOnly(qs_buf, comptime bufSlot(root, "qs"));
    try enc.setTensorReadOnly(ks_buf, comptime bufSlot(root, "ks"));
    try enc.setTensorReadOnly(v, comptime bufSlot(root, "v"));
    try enc.setTensorReadOnly(opts.sinks orelse v, comptime bufSlot(root, "sinks"));
    try enc.setTensorReadOnly(opts.state_in orelse out, comptime bufSlot(root, "state_in"));
    try enc.setTensor(out, comptime bufSlot(root, "out"));
    try enc.setTensor(opts.state_out orelse out, comptime bufSlot(root, "state_out"));
    try enc.setValue(graphs.AttnDenseNax256Q8Params, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ plan.nq, plan.h, plan.b }, .{ plan.tg_threads, 1, 1 });
}

/// Dispatch one pass of Metal 4.0 NAX 256-Q8 SDPA (`q8_qk_bf16_v`, `DK=DV=256`).
pub fn denseNax256Q8SdpaPass(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    qi: qs.Tensor,
    ki: qs.Tensor,
    qs_buf: qs.Tensor,
    ks_buf: qs.Tensor,
    v: qs.Tensor,
    out: qs.Tensor,
    opts: DenseNax256Q8Opts,
) qs.Error!void {
    if (!dev.info.supportsNax()) return qs.Error.UnsupportedOperation;
    const plan = try validateDenseNax256Q8Meta(
        TensorMeta.fromTensor(qi),
        TensorMeta.fromTensor(ki),
        TensorMeta.fromTensor(qs_buf),
        TensorMeta.fromTensor(ks_buf),
        TensorMeta.fromTensor(v),
        TensorMeta.fromTensor(out),
        if (opts.sinks) |t| TensorMeta.fromTensor(t) else null,
        if (opts.state_in) |t| TensorMeta.fromTensor(t) else null,
        if (opts.state_out) |t| TensorMeta.fromTensor(t) else null,
        opts.scale,
        opts.causal,
        opts.window,
        opts.wm,
        opts.kb_begin,
        opts.kb_end,
        opts.first_pass,
        opts.last_pass,
    );
    const hkv: u64 = @intCast(ki.shape[1]);
    const facts: op_contract.Facts(Q256_ARG) = .init(.{
        .qi = qi.facts(),
        .ki = ki.facts(),
        .qs_buf = qs_buf.facts(),
        .ks_buf = ks_buf.facts(),
        .v = v.facts(),
        .sinks = if (opts.sinks) |t| t.facts() else null,
        .state_in = if (!opts.first_pass) (if (opts.state_in) |t| t.facts() else null) else null,
        .out = out.facts(),
        .state_out = if (!opts.last_pass) (if (opts.state_out) |t| t.facts() else null) else null,
    });
    const val = try op_contract.validate(&dense_256q8_contract, .metal, &facts, .{
        .h = plan.h,
        .qs_need = @as(u64, plan.b) * @as(u64, plan.h) * @as(u64, plan.nq),
        .ks_need = @as(u64, plan.b) * hkv * @as(u64, @intCast(plan.params.NK)),
        .state_needed = plan.state_needed,
    });
    const ticket = val.ticket();

    if (plan.wm == 4) {
        try dispatch256Q8Graph(
            graphs.graph_attn_dense_nax_256q8_wm4_bf16,
            fusion_gen.attn_dense_nax_256q8_wm4_bf16_metal_fn,
            fusion_gen.attn_dense_nax_256q8_wm4_bf16_metal_msl,
            fusion_gen.attn_dense_nax_256q8_wm4_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            ticket,
            qi,
            ki,
            qs_buf,
            ks_buf,
            v,
            out,
            opts,
            plan,
        );
    } else {
        try dispatch256Q8Graph(
            graphs.graph_attn_dense_nax_256q8_wm2_bf16,
            fusion_gen.attn_dense_nax_256q8_wm2_bf16_metal_fn,
            fusion_gen.attn_dense_nax_256q8_wm2_bf16_metal_msl,
            fusion_gen.attn_dense_nax_256q8_wm2_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            ticket,
            qi,
            ki,
            qs_buf,
            ks_buf,
            v,
            out,
            opts,
            plan,
        );
    }
}

// ============================================================================
// 4. General Flash-INT8 D=128 (`AttnFlashInt8D128Core`, `q8_qkv`)
// ============================================================================

pub const FlashInt8D128Plan = struct {
    out_dtype: qs.DType,
    grid_x: u32,
    h: u32,
    params: graphs.AttnFlashInt8D128Params,
};

pub fn validateFlashInt8D128Meta(
    qi: TensorMeta,
    ki: TensorMeta,
    vi: TensorMeta,
    qs_meta: TensorMeta,
    ks_meta: TensorMeta,
    vm: TensorMeta,
    out: TensorMeta,
    scale: f32,
) qs.Error!FlashInt8D128Plan {
    if (qi.dtype != .int8 or ki.dtype != .int8 or vi.dtype != .int8 or
        qs_meta.dtype != .float32 or ks_meta.dtype != .float32 or vm.dtype != .float32)
    {
        return qs.Error.InvalidDType;
    }
    if (out.dtype != .bfloat16 and out.dtype != .float16) return qs.Error.InvalidDType;
    if (!qi.isRowContiguous() or !ki.isRowContiguous() or !vi.isRowContiguous() or
        !qs_meta.isRowContiguous() or !ks_meta.isRowContiguous() or !vm.isRowContiguous() or !out.isRowContiguous())
    {
        return qs.Error.InvalidShape;
    }
    if (!std.math.isFinite(scale) or scale <= 0.0) return qs.Error.InvalidShape;

    var h: usize = 0;
    var lq: usize = 0;
    if (qi.ndim == 3) {
        if (qi.shape[2] != 128) return qs.Error.InvalidShape;
        h = qi.shape[0];
        lq = qi.shape[1];
    } else if (qi.ndim == 4) {
        if (qi.shape[0] != 1 or qi.shape[3] != 128) return qs.Error.InvalidShape;
        h = qi.shape[1];
        lq = qi.shape[2];
    } else {
        return qs.Error.InvalidShape;
    }

    var kvh: usize = 0;
    var seq_len: usize = 0;
    if (ki.ndim == 3) {
        if (ki.shape[2] != 128) return qs.Error.InvalidShape;
        kvh = ki.shape[0];
        seq_len = ki.shape[1];
    } else if (ki.ndim == 4) {
        if (ki.shape[0] != 1 or ki.shape[3] != 128) return qs.Error.InvalidShape;
        kvh = ki.shape[1];
        seq_len = ki.shape[2];
    } else {
        return qs.Error.InvalidShape;
    }

    if (h == 0 or lq == 0 or kvh == 0 or seq_len == 0 or (h % kvh) != 0) return qs.Error.InvalidShape;
    if (h > std.math.maxInt(i32) or lq > std.math.maxInt(i32) or kvh > std.math.maxInt(i32) or seq_len > std.math.maxInt(i32)) {
        return qs.Error.InvalidShape;
    }
    if (vi.elemCount() < kvh * seq_len * 128) return qs.Error.InvalidShape;
    if (qs_meta.elemCount() < h * lq) return qs.Error.InvalidShape;
    const nb = shared.ceilDiv(@intCast(seq_len), 32);
    if (ks_meta.elemCount() < kvh * @as(usize, nb)) return qs.Error.InvalidShape;
    if (vm.elemCount() < kvh * 128) return qs.Error.InvalidShape;
    if (out.elemCount() < lq * h * 128) return qs.Error.InvalidShape;

    return .{
        .out_dtype = out.dtype,
        .grid_x = shared.ceilDiv(@intCast(lq), 64),
        .h = @intCast(h),
        .params = .{
            .H = @intCast(h),
            .LQ = @intCast(lq),
            .L = @intCast(seq_len),
            .KVH = @intCast(kvh),
            .scale_log2e = scale * LOG2E_F32,
        },
    };
}

const FlashRoute = enum { bf16, f16 };
const FLASH_ARG = enum { qi, ki, vi, qs_buf, ks_buf, vm, out };
const FlashScalars = struct {
    h: u64,
    lq: u64,
    kvh: u64,
    seq_len: u64,
    nb: u64,
};
const flash_int8_contract = op_contract.OpContract(FLASH_ARG, FlashRoute, FlashScalars, void){
    .args = .init(.{
        .qi = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = layoutAll(FlashRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .ki = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = layoutAll(FlashRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .vi = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.int8), .dtype_as = null, .layout = layoutAll(FlashRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .qs_buf = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(FlashRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .ks_buf = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(FlashRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .vm = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.only(.float32), .dtype_as = null, .layout = layoutAll(FlashRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
        .out = .{ .role = .buffer_wo, .required = true, .rank = .at_least_1, .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 }), .dtype_as = null, .layout = layoutAll(FlashRoute, .row_contiguous), .extent = .at_least, .in_place_with = null },
    }),
    .index = .initFill(.unread),
    .kernels = .init(.{
        .bf16 = &.{fusion_gen.attn_flash_int8_d128_bf16_metal_fn},
        .f16 = &.{fusion_gen.attn_flash_int8_d128_f16_metal_fn},
    }),
    .dims = struct {
        fn check(_: *const op_contract.Facts(FLASH_ARG), s: FlashScalars) op_contract.Error!op_contract.Need(FLASH_ARG, void) {
            return .{
                .dims = {},
                .elems = .init(.{
                    .qi = s.h * s.lq * 128,
                    .ki = s.kvh * s.seq_len * 128,
                    .vi = s.kvh * s.seq_len * 128,
                    .qs_buf = s.h * s.lq,
                    .ks_buf = s.kvh * s.nb,
                    .vm = s.kvh * 128,
                    .out = s.lq * s.h * 128,
                }),
            };
        }
    }.check,
};

fn dispatchFlashInt8Graph(
    comptime g: fusion.tree.Graph,
    comptime fn_z: [:0]const u8,
    comptime msl_src: []const u8,
    comptime mode: qs.MathMode,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    qi: qs.Tensor,
    ki: qs.Tensor,
    vi: qs.Tensor,
    qs_buf: qs.Tensor,
    ks_buf: qs.Tensor,
    vm: qs.Tensor,
    out: qs.Tensor,
    plan: FlashInt8D128Plan,
) qs.Error!void {
    const root = g.single;
    const pso = try cache.getOrCompileBundle(dev, .{ .fn_name_z = fn_z, .msl_source = msl_src, .math_mode = mode });
    try checkPsoOccupancy(pso, 128);
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(qi, comptime bufSlot(root, "qi"));
    try enc.setTensorReadOnly(ki, comptime bufSlot(root, "ki"));
    try enc.setTensorReadOnly(vi, comptime bufSlot(root, "vi"));
    try enc.setTensorReadOnly(qs_buf, comptime bufSlot(root, "qs"));
    try enc.setTensorReadOnly(ks_buf, comptime bufSlot(root, "ks"));
    try enc.setTensorReadOnly(vm, comptime bufSlot(root, "vm"));
    try enc.setTensor(out, comptime bufSlot(root, "out"));
    try enc.setValue(graphs.AttnFlashInt8D128Params, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, .{ plan.grid_x, plan.h, 1 }, .{ 128, 1, 1 });
}

/// Dispatch Metal 4.0 NAX General Flash-INT8 SDPA (`q8_qkv`, `D=128`, token-major `[LQ, H, 128]` BF16 or FP16 output).
pub fn flashInt8D128(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    qi: qs.Tensor,
    ki: qs.Tensor,
    vi: qs.Tensor,
    qs_buf: qs.Tensor,
    ks_buf: qs.Tensor,
    vm: qs.Tensor,
    out: qs.Tensor,
    scale: f32,
) qs.Error!void {
    if (!dev.info.supportsNax()) return qs.Error.UnsupportedOperation;
    const plan = try validateFlashInt8D128Meta(
        TensorMeta.fromTensor(qi),
        TensorMeta.fromTensor(ki),
        TensorMeta.fromTensor(vi),
        TensorMeta.fromTensor(qs_buf),
        TensorMeta.fromTensor(ks_buf),
        TensorMeta.fromTensor(vm),
        TensorMeta.fromTensor(out),
        scale,
    );
    const route: FlashRoute = if (plan.out_dtype == .bfloat16) .bf16 else .f16;
    const nb: u64 = shared.ceilDiv(@intCast(plan.params.L), 32);
    const facts: op_contract.Facts(FLASH_ARG) = .init(.{
        .qi = qi.facts(),
        .ki = ki.facts(),
        .vi = vi.facts(),
        .qs_buf = qs_buf.facts(),
        .ks_buf = ks_buf.facts(),
        .vm = vm.facts(),
        .out = out.facts(),
    });
    const val = try op_contract.validate(&flash_int8_contract, route, &facts, .{
        .h = @intCast(plan.params.H),
        .lq = @intCast(plan.params.LQ),
        .kvh = @intCast(plan.params.KVH),
        .seq_len = @intCast(plan.params.L),
        .nb = nb,
    });
    const ticket = val.ticket();

    if (route == .bf16) {
        try dispatchFlashInt8Graph(
            graphs.graph_attn_flash_int8_d128_bf16,
            fusion_gen.attn_flash_int8_d128_bf16_metal_fn,
            fusion_gen.attn_flash_int8_d128_bf16_metal_msl,
            fusion_gen.attn_flash_int8_d128_bf16_metal_math_mode,
            dev,
            cache,
            enc,
            ticket,
            qi,
            ki,
            vi,
            qs_buf,
            ks_buf,
            vm,
            out,
            plan,
        );
    } else {
        try dispatchFlashInt8Graph(
            graphs.graph_attn_flash_int8_d128_f16,
            fusion_gen.attn_flash_int8_d128_f16_metal_fn,
            fusion_gen.attn_flash_int8_d128_f16_metal_msl,
            fusion_gen.attn_flash_int8_d128_f16_metal_math_mode,
            dev,
            cache,
            enc,
            ticket,
            qi,
            ki,
            vi,
            qs_buf,
            ks_buf,
            vm,
            out,
            plan,
        );
    }
}

// Comptime ABI lock across all 10 INT8 attention graphs.
comptime {
    @setEvalBranchQuota(500_000);
    std.debug.assert(paramsSlot(graphs.graph_attn_int8_quant_q1_d128.single) == 3);
    std.debug.assert(paramsSlot(graphs.graph_attn_int8_quant_k32_d128_mean.single) == 4);
    std.debug.assert(paramsSlot(graphs.graph_attn_int8_quant_q64_d256.single) == 3);
    std.debug.assert(paramsSlot(graphs.graph_attn_int8_quant_q32_d256.single) == 3);
    std.debug.assert(paramsSlot(graphs.graph_attn_int8_quant_k32_d256_mean.single) == 4);
    std.debug.assert(paramsSlot(graphs.graph_attn_int8_vprep_d128.single) == 3);
    std.debug.assert(paramsSlot(graphs.graph_attn_dense_nax_256q8_wm4_bf16.single) == 9);
    std.debug.assert(paramsSlot(graphs.graph_attn_dense_nax_256q8_wm2_bf16.single) == 9);
    std.debug.assert(paramsSlot(graphs.graph_attn_flash_int8_d128_bf16.single) == 7);
    std.debug.assert(paramsSlot(graphs.graph_attn_flash_int8_d128_f16.single) == 7);
}
