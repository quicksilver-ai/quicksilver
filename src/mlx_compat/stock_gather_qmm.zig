// SPDX-License-Identifier: Apache-2.0
//! The one owner of `gather_qmm`: MLX 0.33.0's `GatherQMM::eval_gpu`
//! (`mlx/backend/metal/quantized.cpp:2711-2831`) and the kernels it picks, for every mode, dtype,
//! bit width, group size and direction that MLX has:
//! - `gather_qmm_rhs{,_nax}` (`:2117-2396`): one row per batch entry, sorted `rhs_indices`.
//! - `gather_qmm{_t,_n}` and `gather_qmm_t_nax` (`:1298-1390, 1880-1975`): matrix times matrix.
//! - `gather_qmv{,_fast}` (`:1977-2046`): few rows, transposed `w`.
//! - `gather_qvm` (`:2048-2115`): few rows, `w` as stored.
//! The kernels are MLX's own files, vendored whole.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_kernel = @import("stock_kernel.zig");
const stock_matmul_ext = @import("stock_matmul_ext.zig");
const stock_route = @import("stock_route.zig");

pub const FloatDType = stock_route.FloatDType;
pub const KernelName = stock_route.KernelName;
const MAX_DIMS = ext.types.MAX_DIMS;

pub const Mode = enum {
    affine,
    mxfp8,
    mxfp4,
    nvfp4,

    fn scaleDType(self: Mode, dtype: FloatDType) ext.DType {
        return if (self == .affine) dtype.toDType() else .uint8;
    }
};

pub const Call = struct {
    mode: Mode,
    dtype: FloatDType,
    bits: u32,
    group_size: u32,
    /// nvfp4 only: one float32 scale per expert.
    has_global_scale: bool = false,
    transpose: bool,
    /// `x.shape(-2)`, `out.shape(-1)` and `x.shape(-1)`.
    m: u32,
    n: u32,
    k: u32,
    /// Batch entries of the output, and experts in `w`.
    b: u32,
    e: u32,
    /// `sorted_indices && !lhs_indices` (`ops.cpp:5965`).
    right_sorted: bool,
    supports_nax: bool,
    enable_tf32: bool,
    arch_gen: u32,
    arch_size: u8,
};

pub const Path = enum { rhs, qmm, qmv, qvm };

pub const Plan = struct {
    call: Call,
    path: Path,
    use_nax: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    /// `rhs` only: function constants 201 and 202.
    align_n: bool = false,
    align_k: bool = false,

    pub fn unit(self: *const Plan) metal_units.UnitId {
        if (self.call.mode == .affine) return if (self.use_nax) .kg_ops_mlx_all_quantized_nax else .kg_ops_mlx_all_quantized;
        return if (self.use_nax) .kg_ops_mlx_all_fp_quantized_nax else .kg_ops_mlx_all_fp_quantized;
    }
};

const ceilDiv = root.types.ceilDiv;

/// `GatherQMM::eval_gpu` from `quantized.cpp:2742` on. Every dimension of `c` is at least 1.
pub fn plan(c: Call) Plan {
    const hgs = @intFromBool(c.has_global_scale);
    const mode = @tagName(c.mode);
    const t = c.dtype.typeString();
    const may_nax = c.supports_nax and (c.enable_tf32 or c.dtype != .float32);

    if (c.m == 1 and c.b >= 16 and c.right_sorted and c.b / c.e >= 4) {
        const bm: u32 = if (!may_nax) 16 else if (c.b / c.e < 64) 32 else 64;
        const bn: u32 = if (may_nax) 64 else 32;
        const bk = bn;
        const base = KernelName.print("{s}_gather_qmm_rhs{s}_{s}_gs_{d}_b_{d}_hgs_{d}_t_{d}", .{ mode, if (may_nax) "_nax" else "", t, c.group_size, c.bits, hgs, @intFromBool(c.transpose) });
        return .{
            .call = c,
            .path = .rhs,
            .use_nax = may_nax,
            .grid = .{ ceilDiv(c.n, bn), @min(c.b, ceilDiv(c.b, bm) + c.e - 1), 1 },
            .group_dims = .{ 32, 2, if (may_nax) 2 else 1 },
            .kernel_name = if (may_nax) KernelName.print("{s}_bm_{d}_bn_{d}", .{ base.slice(), bm, bn }) else base,
            .align_n = c.n % bn == 0,
            .align_k = c.k % bk == 0,
        };
    }

    const vector_limit: u32 = if (c.transpose) stock_route.getQmvBatchLimit(c.k, c.n, c.arch_gen, c.arch_size) else 4;
    if (c.m >= vector_limit) {
        const use_nax = may_nax and c.transpose and c.k % 64 == 0;
        const tile: u32 = if (use_nax) 64 else 32;
        const base = KernelName.print("{s}_gather_qmm_{s}{s}_{s}_gs_{d}_b_{d}_hgs_{d}_alN_{d}_batch_0_bm_{d}_bn_{d}", .{ mode, if (c.transpose) "t" else "n", if (use_nax) "_nax" else "", t, c.group_size, c.bits, hgs, @intFromBool(c.transpose and c.n % tile == 0), tile, tile });
        return .{
            .call = c,
            .path = .qmm,
            .use_nax = use_nax,
            .grid = .{ ceilDiv(c.n, tile), ceilDiv(c.m, tile), c.b },
            .group_dims = .{ 32, 2, 2 },
            .kernel_name = if (use_nax) KernelName.print("{s}_wm_2_wn_2", .{base.slice()}) else base,
        };
    }

    const fast = c.n % 8 == 0 and c.k % stock_route.qmvFastKAlignment(c.bits) == 0;
    const func: []const u8 = if (!c.transpose) "qvm" else if (fast) "qmv_fast" else "qmv";
    const bn: u32 = if (c.transpose) 8 else @as(u32, @min(c.group_size, 32)) * 2;
    return .{
        .call = c,
        .path = if (c.transpose) .qmv else .qvm,
        .use_nax = false,
        .grid = .{ c.m, ceilDiv(c.n, bn), c.b },
        .group_dims = .{ 32, 2, 1 },
        .kernel_name = KernelName.print("{s}_gather_{s}_{s}_gs_{d}_b_{d}_hgs_{d}", .{ mode, func, t, c.group_size, c.bits, hgs }),
    };
}

/// `mode`, group size, bits and `hgs` of every specialization in `quantized.metal` and
/// `fp_quantized.metal`, times the three dtypes: `{0}` is the mode, `{1}` the rest of the name.
const SPECIALIZATIONS: [75][2][]const u8 = blk: {
    @setEvalBranchQuota(100_000);
    var out: [75][2][]const u8 = undefined;
    var i: usize = 0;
    for ([_][]const u8{ "float", "float16_t", "bfloat16_t" }) |t| {
        for ([_]u32{ 32, 64, 128 }) |gs| {
            for ([_]u32{ 1, 2, 3, 4, 5, 6, 8 }) |bits| {
                out[i] = .{ "affine", std.fmt.comptimePrint("{s}_gs_{d}_b_{d}_hgs_0", .{ t, gs, bits }) };
                i += 1;
            }
        }
        for ([_][2][]const u8{ .{ "mxfp4", "32_b_4_hgs_0" }, .{ "mxfp8", "32_b_8_hgs_0" }, .{ "nvfp4", "16_b_4_hgs_0" }, .{ "nvfp4", "16_b_4_hgs_1" } }) |fp| {
            out[i] = .{ fp[0], t ++ "_gs_" ++ fp[1] };
            i += 1;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

fn kernelNames(comptime forms: []const [2][]const u8) *const [SPECIALIZATIONS.len * forms.len][:0]const u8 {
    comptime {
        @setEvalBranchQuota(20_000_000);
        var out: [SPECIALIZATIONS.len * forms.len][:0]const u8 = undefined;
        for (SPECIALIZATIONS, 0..) |s, i| {
            for (forms, 0..) |f, j| out[i * forms.len + j] = std.fmt.comptimePrint("{s}{s}{s}{s}", .{ s[0], f[0], s[1], f[1] });
        }
        const final = out;
        return &final;
    }
}

const Arg = enum { w, scales, third, x, lhs, rhs, out };

fn arg(role: op_contract.OperandRole, required: bool, dtypes: op_contract.DTypeSet, layout: op_contract.Layout) op_contract.ArgContract(Path) {
    return .{
        .role = role,
        .required = required,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(layout),
        .extent = .exact,
        .in_place_with = null,
    };
}

const FLOATS = op_contract.DTypeSet.fromSlice(&.{ .float16, .bfloat16, .float32 });
const SCALES = op_contract.DTypeSet.fromSlice(&.{ .float16, .bfloat16, .float32, .uint8 });

const Dims = struct { plan: *const Plan, x_batch: u64 };

/// Elements per operand. `third` holds the affine biases or nvfp4's global scale. On the `rhs`
/// path `lhs` holds the group offsets and `rhs` is absent.
fn dims(facts: *const op_contract.Facts(Arg), d: Dims) op_contract.Error!op_contract.Need(Arg, Dims) {
    const mul = op_contract.checkedMulU64;
    const c = &d.plan.call;
    if (c.m == 0 or c.n == 0 or c.k == 0 or c.b == 0 or c.e == 0) return error.InvalidShape;
    const dt = c.dtype.toDType();
    if (facts.get(.x).?.dtype != dt or facts.get(.out).?.dtype != dt) return error.InvalidDType;
    if (facts.get(.scales).?.dtype != c.mode.scaleDType(c.dtype)) return error.InvalidDType;
    const third_dt: ?ext.DType = if (c.mode == .affine) dt else if (c.has_global_scale) .float32 else null;
    const third_got: ?ext.DType = if (facts.get(.third)) |f| f.dtype else null;
    if (third_got != third_dt) return error.InvalidDType;
    const is_rhs = d.plan.path == .rhs;
    if (facts.get(.lhs).?.dtype != @as(ext.DType, if (is_rhs) .int32 else .uint32)) return error.InvalidDType;
    if ((facts.get(.rhs) == null) != is_rhs) return error.InvalidShape;

    const rows = try mul(c.e, if (c.transpose) c.n else c.k);
    const cols: u64 = if (c.transpose) c.k else c.n;
    if (cols % c.group_size != 0 or cols * c.bits % 32 != 0) return error.InvalidShape;
    const n_scales = try mul(rows, cols / c.group_size);
    return .{ .dims = d, .elems = .init(.{
        .w = try mul(rows, cols * c.bits / 32),
        .scales = n_scales,
        .third = if (c.mode == .affine) n_scales else c.e,
        .x = try mul(try mul(d.x_batch, c.m), c.k),
        .lhs = if (is_rhs) c.e else c.b,
        .rhs = c.b,
        .out = try mul(try mul(c.b, c.m), c.n),
    }) };
}

const contract: op_contract.OpContract(Arg, Path, Dims, Dims) = .{
    .args = .init(.{
        .w = arg(.buffer_ro, true, .only(.uint32), .strided),
        .scales = arg(.buffer_ro, true, SCALES, .strided),
        .third = arg(.buffer_ro, false, FLOATS, .strided),
        .x = arg(.buffer_ro, true, FLOATS, .strided),
        .lhs = arg(.buffer_ro, true, .fromSlice(&.{ .uint32, .int32 }), .strided),
        .rhs = arg(.buffer_ro, false, .only(.uint32), .strided),
        .out = arg(.buffer_wo, true, FLOATS, .row_contiguous),
    }),
    .kernels = .init(.{
        .rhs = kernelNames(&.{
            .{ "_gather_qmm_rhs_", "_t_0" },
            .{ "_gather_qmm_rhs_", "_t_1" },
            .{ "_gather_qmm_rhs_nax_", "_t_0_bm_32_bn_64" },
            .{ "_gather_qmm_rhs_nax_", "_t_0_bm_64_bn_64" },
            .{ "_gather_qmm_rhs_nax_", "_t_1_bm_32_bn_64" },
            .{ "_gather_qmm_rhs_nax_", "_t_1_bm_64_bn_64" },
        }),
        .qmm = kernelNames(&.{
            .{ "_gather_qmm_n_", "_alN_0_batch_0_bm_32_bn_32" },
            .{ "_gather_qmm_t_", "_alN_0_batch_0_bm_32_bn_32" },
            .{ "_gather_qmm_t_", "_alN_1_batch_0_bm_32_bn_32" },
            .{ "_gather_qmm_t_nax_", "_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2" },
            .{ "_gather_qmm_t_nax_", "_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2" },
        }),
        .qmv = kernelNames(&.{ .{ "_gather_qmv_", "" }, .{ "_gather_qmv_fast_", "" } }),
        .qvm = kernelNames(&.{.{ "_gather_qvm_", "" }}),
    }),
    .dims = dims,
};

pub const Operands = struct {
    x: ext.Tensor,
    w: ext.Tensor,
    scales: ext.Tensor,
    /// The affine biases, or nvfp4's global scale.
    third: ?ext.Tensor,
    /// uint32, both of the output's batch shape. The `rhs` path reads only `rhs_indices`,
    /// row-contiguous, and needs `x`, `w`, `scales` and `third` row-contiguous too.
    lhs_indices: ext.Tensor,
    rhs_indices: ext.Tensor,
    /// `rhs` path only: scratch for `e` int32 group offsets.
    offsets: ?ext.Tensor,
    out: ext.Tensor,
};

pub fn encode(ctx: *root.Context, enc: *ext.Encoder, p: *const Plan, o: Operands) ext.Error!void {
    const c = &p.call;
    const is_rhs = p.path == .rhs;
    if (is_rhs != (o.offsets != null)) return ext.Error.InvalidShape;
    if (o.x.ndim < 2 or o.w.ndim < 2 or o.scales.ndim < 2) return ext.Error.InvalidShape;
    const facts: op_contract.Facts(Arg) = .init(.{
        .w = o.w.facts(),
        .scales = o.scales.facts(),
        .third = if (o.third) |t| t.facts() else null,
        .x = o.x.facts(),
        .lhs = (o.offsets orelse o.lhs_indices).facts(),
        .rhs = if (is_rhs) null else o.rhs_indices.facts(),
        .out = o.out.facts(),
    });
    var x_batch: u64 = 1;
    for (o.x.shape[0 .. o.x.ndim - 2]) |d| x_batch *= std.math.cast(u32, d) orelse return ext.Error.InvalidShape;
    // The rhs path never reads lhs_indices: row i of x belongs to index i.
    if (is_rhs and x_batch != c.b) return ext.Error.InvalidShape;
    const v = try op_contract.validate(&contract, p.path, &facts, .{ .plan = p, .x_batch = x_batch });

    var fc: root.FnConstants = .{};
    if (is_rhs) {
        fc.putBool(201, p.align_n) catch return ext.Error.InvalidShape;
        fc.putBool(202, p.align_k) catch return ext.Error.InvalidShape;
    }
    const pso = try ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, metal_units.get(p.unit()).source, p.kernel_name.sliceZ(), .mlx_stock, &fc);
    const k: i32 = @intCast(c.k);
    const n: i32 = @intCast(c.n);

    if (o.offsets) |offsets| {
        try stock_matmul_ext.encodeGatherMmOffsets(ctx, enc, o.rhs_indices, offsets, c.b, c.e);
        const rows: i32 = @intCast(c.b);
        const e: i32 = @intCast(c.e);
        try enc.bindPipeline(v.ticket(), pso);
        try enc.setTensorReadOnly(o.x, 0);
        try enc.setTensorReadOnly(o.w, 1);
        try enc.setTensorReadOnly(o.scales, 2);
        if (o.third) |t| try enc.setTensorReadOnly(t, 3);
        try enc.setTensorReadOnly(offsets, 4);
        try enc.setTensor(o.out, 5);
        try enc.setValue(i32, &rows, 6);
        try enc.setValue(i32, &n, 7);
        try enc.setValue(i32, &k, 8);
        try enc.setValue(i32, &e, 9);
        return enc.launchThreadgroups(v.ticket(), p.grid, p.group_dims);
    }

    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(o.w, 0);
    try enc.setTensorReadOnly(o.scales, 1);
    if (o.third) |t| try enc.setTensorReadOnly(t, 2);
    try enc.setTensorReadOnly(o.x, 3);
    try enc.setTensorReadOnly(o.lhs_indices, 4);
    try enc.setTensorReadOnly(o.rhs_indices, 5);
    try enc.setTensor(o.out, 6);
    try enc.setValue(i32, &k, 7);
    try enc.setValue(i32, &n, 8);
    var slot: u32 = 9;
    if (p.path == .qmm) {
        const m: i32 = @intCast(c.m);
        try enc.setValue(i32, &m, slot);
        slot += 1;
    }

    // `add_strides_and_shapes` (quantized.cpp:155-183).
    slot = try setShape(enc, o.x, slot);
    slot = try setShape(enc, o.w, slot);
    slot = try setSlice(enc, i64, o.scales.strides[0..o.scales.ndim], slot);
    if (c.mode == .affine) {
        const b = o.third orelse return ext.Error.InvalidShape;
        slot = try setSlice(enc, i64, b.strides[0..b.ndim], slot);
    }

    // `add_gather_strides_and_shapes` (quantized.cpp:185-200).
    const nd: usize = o.lhs_indices.ndim;
    if (o.rhs_indices.ndim != nd or !std.mem.eql(i32, o.lhs_indices.shape[0..nd], o.rhs_indices.shape[0..nd])) return ext.Error.InvalidShape;
    var strides: [2]stock_kernel.Strides = @splat(@splat(0));
    @memcpy(strides[0][0..nd], o.lhs_indices.strides[0..nd]);
    @memcpy(strides[1][0..nd], o.rhs_indices.strides[0..nd]);
    const col = stock_kernel.collapse_contiguous_dims(2, o.lhs_indices.shape[0..nd], strides);
    // The kernels read entry 0 of a scalar batch too: pass shape {1}, strides {0}.
    const col_nd: usize = @max(col.ndim, 1);
    const col_nd_i32: i32 = @intCast(col_nd);
    try enc.setValue(i32, &col_nd_i32, slot);
    slot = try setSlice(enc, i32, col.shape[0..col_nd], slot + 1);
    slot = try setSlice(enc, i64, col.strides[0][0..col_nd], slot);
    _ = try setSlice(enc, i64, col.strides[1][0..col_nd], slot);
    return enc.launchThreadgroups(v.ticket(), p.grid, p.group_dims);
}

/// Batch rank, shape and strides of a matrix operand. Returns the next free slot.
fn setShape(enc: *ext.Encoder, t: ext.Tensor, slot: u32) ext.Error!u32 {
    const batch_nd: i32 = @intCast(t.ndim - 2);
    try enc.setValue(i32, &batch_nd, slot);
    const next = try setSlice(enc, i32, t.shape[0..t.ndim], slot + 1);
    return setSlice(enc, i64, t.strides[0..t.ndim], next);
}

fn setSlice(enc: *ext.Encoder, comptime T: type, s: []const T, slot: u32) ext.Error!u32 {
    const bytes = std.mem.sliceAsBytes(s);
    try enc.setBytes(bytes.ptr, bytes.len, slot);
    return slot + 1;
}
