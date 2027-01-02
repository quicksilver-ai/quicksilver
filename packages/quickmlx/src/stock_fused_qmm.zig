// SPDX-License-Identifier: Apache-2.0
//! Two of stock MLX's 4-bit matmuls with the same x and the SwiGLU of their results, in one dispatch: `gate`, `up` and
//! `silu(gate) * up` of an MLP. The kernels are the KGDAG graphs of `packages/quickgroup-fusion/src/mlx_graphs.zig`, whose
//! core calls MLX's own functions. The result has the bits of the separate kernels (`test/gpu/fusion_mlx.zig`).

const std = @import("std");
const qs_image_opts = @import("qs_image_opts");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const op_contract = root.op_contract;
const metal_units = catalog.metal_units;
const compiled_kernels = metal_units.compiled_kernels;
const stock_route = @import("stock_route.zig");

pub const Weights = struct { w: ext.Tensor, scales: ext.Tensor, biases: ext.Tensor };

/// In the order of the kernels' buffer slots. The parameters follow the last one.
pub const Arg = enum { x_in, gate_w, gate_scales, gate_biases, up_w, up_scales, up_biases, y_out };
pub const PARAMS_SLOT: u32 = @typeInfo(Arg).@"enum".field_names.len;

pub const NaxParams = metal_units.MlxQ4SwigluNaxParams;
pub const QmvParams = metal_units.MlxQ4SwigluQmvParams;

const Route = enum { nax_bf16, nax_f16, qmv_bf16, qmv_f16 };

const Kernel = struct {
    route: Route,
    /// The matmul that the fused kernel runs twice; stock's choice (`stock_route.chooseQmm`) selects the fused kernel.
    matmul: []const u8,
    name: [:0]const u8,
};

pub const KERNELS = [_]Kernel{
    .{ .route = .nax_bf16, .matmul = "affine_qmm_t_nax_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .name = "qs_fus__mlx_q4_swiglu_nax_bf16" },
    .{ .route = .nax_f16, .matmul = "affine_qmm_t_nax_float16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .name = "qs_fus__mlx_q4_swiglu_nax_f16" },
    .{ .route = .qmv_bf16, .matmul = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4", .name = "qs_fus__mlx_q4_swiglu_qmv_bf16" },
    .{ .route = .qmv_f16, .matmul = "affine_qmv_fast_float16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4", .name = "qs_fus__mlx_q4_swiglu_qmv_f16" },
};

const Dims = struct { m: u32, n: u32, k: u32, nax: bool };

fn dims(facts: *const op_contract.Facts(Arg), d: Dims) op_contract.Error!op_contract.Need(Arg, Dims) {
    _ = facts;
    if (d.m == 0 or d.n == 0 or d.k == 0) return error.InvalidShape;
    // `qmm_t_nax_staged_impl` writes whole 64-column tiles; `qmv_fast_impl` whole groups of 8 rows, x in steps of 512.
    const n_step: u32 = if (d.nax) 64 else 8;
    const k_step: u32 = if (d.nax) 64 else 512;
    if (d.n % n_step != 0 or d.k % k_step != 0) return error.InvalidShape;
    const w = try op_contract.checkedMulU64(d.n, d.k / 8);
    const groups = try op_contract.checkedMulU64(d.n, d.k / 64);
    return .{ .dims = d, .elems = .init(.{
        .x_in = try op_contract.checkedMulU64(d.m, d.k),
        .gate_w = w,
        .gate_scales = groups,
        .gate_biases = groups,
        .up_w = w,
        .up_scales = groups,
        .up_biases = groups,
        .y_out = try op_contract.checkedMulU64(d.m, d.n),
    }) };
}

/// `y_out` is read as well: it holds `gate` between the two matmuls. No operand may overlap it.
fn contractFor(comptime dt: ext.DType) op_contract.OpContract(Arg, Route, Dims, Dims) {
    const arg = struct {
        fn of(comptime role: op_contract.OperandRole, comptime d: ext.DType) op_contract.ArgContract(Route) {
            return .{
                .role = role,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(d),
                .dtype_as = null,
                .layout = .initFill(.row_contiguous),
                .extent = .exact,
                .in_place_with = null,
            };
        }
    }.of;
    var names: std.EnumArray(Route, []const [:0]const u8) = .initFill(&.{});
    for (KERNELS) |k| names.set(k.route, &.{k.name});
    return .{
        .args = .init(.{
            .x_in = arg(.buffer_ro, dt),
            .gate_w = arg(.buffer_ro, .uint32),
            .gate_scales = arg(.buffer_ro, dt),
            .gate_biases = arg(.buffer_ro, dt),
            .up_w = arg(.buffer_ro, .uint32),
            .up_scales = arg(.buffer_ro, dt),
            .up_biases = arg(.buffer_ro, dt),
            .y_out = arg(.buffer_rw, dt),
        }),
        .kernels = names,
        .dims = dims,
    };
}

const bf16_contract = contractFor(.bfloat16);
const f16_contract = contractFor(.float16);

/// The fused kernel for two matmuls that stock runs with `plan`; null if there is none.
pub fn kernelFor(plan: *const stock_route.QmmPlan) ?Kernel {
    for (KERNELS) |k| if (std.mem.eql(u8, k.matmul, plan.kernel_name.slice())) return k;
    return null;
}

pub fn pipelineKey(kernel: Kernel) ?root.PipelineCache.StaticKey {
    const unit = if (comptime qs_image_opts.include_all_test_fusions)
        (metal_units.findDeclared(&compiled_kernels.Q4_SWIGLU_KERNELS, kernel.name) orelse
            metal_units.fusionUnitFor(kernel.name) orelse
            return null)
    else blk: {
        if (comptime !qs_image_opts.include_mlx_fusions) return null;
        break :blk metal_units.findDeclared(&compiled_kernels.Q4_SWIGLU_KERNELS, kernel.name) orelse return null;
    };
    return .{ .source = unit.source, .name = kernel.name, .math_mode = unit.modes[0] };
}

/// `y = silu(x @ gate^T) * (x @ up^T)`, on the grid of `plan`, stock's plan for one of the two matmuls.
pub fn encode(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: *const stock_route.QmmPlan,
    x: ext.Tensor,
    gate: Weights,
    up: Weights,
    y: ext.Tensor,
    m: u32,
    n: u32,
    k: u32,
) ext.Error!void {
    const kernel = kernelFor(plan) orelse return ext.Error.UnsupportedOperation;
    const tensors: std.EnumArray(Arg, ext.Tensor) = .init(.{
        .x_in = x,
        .gate_w = gate.w,
        .gate_scales = gate.scales,
        .gate_biases = gate.biases,
        .up_w = up.w,
        .up_scales = up.scales,
        .up_biases = up.biases,
        .y_out = y,
    });
    var facts: op_contract.Facts(Arg) = .initFill(null);
    for (std.enums.values(Arg)) |a| facts.set(a, tensors.get(a).facts());
    const nax = kernel.route == .nax_bf16 or kernel.route == .nax_f16;
    const d: Dims = .{ .m = m, .n = n, .k = k, .nax = nax };
    const v = switch (kernel.route) {
        .nax_bf16, .qmv_bf16 => try op_contract.validate(&bf16_contract, kernel.route, &facts, d),
        .nax_f16, .qmv_f16 => try op_contract.validate(&f16_contract, kernel.route, &facts, d),
    };
    const key = pipelineKey(kernel) orelse return ext.Error.FunctionNotFound;
    const pso = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, key.source, key.name, key.math_mode);
    try enc.bindPipeline(v.ticket(), pso);
    for (std.enums.values(Arg)) |a| {
        const slot: u32 = @backingInt(a);
        if (a == .y_out) try enc.setTensor(tensors.get(a), slot) else try enc.setTensorReadOnly(tensors.get(a), slot);
    }
    const mi = std.math.cast(i32, m) orelse return ext.Error.InvalidShape;
    const ni = std.math.cast(i32, n) orelse return ext.Error.InvalidShape;
    const ki = std.math.cast(i32, k) orelse return ext.Error.InvalidShape;
    if (nax) {
        try enc.setValue(NaxParams, &.{ .m_dim = mi, .n_dim = ni, .k_dim = ki }, PARAMS_SLOT);
    } else {
        try enc.setValue(QmvParams, &.{ .n_dim = ni, .k_dim = ki }, PARAMS_SLOT);
    }
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.group_dims);
}

comptime {
    @setEvalBranchQuota(100_000);
    for (KERNELS) |k| {
        const require_unit = qs_image_opts.include_all_test_fusions or (qs_image_opts.include_mlx_fusions and compiled_kernels.isDeclared(k.name));
        if (!require_unit) continue;
        const unit = metal_units.fusionUnitFor(k.name) orelse @compileError("missing fusion unit for " ++ k.name);
        if (unit.buffers.len != @typeInfo(Arg).@"enum".field_names.len) @compileError("buffer count mismatch for " ++ k.name);
        for (std.enums.values(Arg)) |a| {
            const idx: usize = @backingInt(a);
            if (!std.mem.eql(u8, unit.buffers[idx].name, @tagName(a)) or unit.buffers[idx].index != idx) {
                @compileError("buffer slot mismatch for " ++ k.name ++ "." ++ @tagName(a));
            }
        }
        if ((unit.params_buffer_index orelse @compileError("missing params slot for " ++ k.name)) != PARAMS_SLOT) {
            @compileError("params slot mismatch for " ++ k.name);
        }
    }
}
