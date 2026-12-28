// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 extended matmul Metal kernels
//! (`mlx/backend/metal/matmul.cpp`, #1369):
//! - `segmented_mm` (`matmul.cpp:3008-3209`): `.kg_ops_mlx_steel_gemm_segmented{,_nax}`
//! - `block_masked_mm` + `gemv_masked` (`matmul.cpp:1873-2279`):
//!   `.kg_ops_mlx_steel_gemm_masked` and `.kg_ops_mlx_gemv_masked`
//! - `gather_mm` (`matmul.cpp:2281-3007`):
//!   `.kg_ops_mlx_gather_mm_offsets`, `.kg_ops_mlx_steel_gemm_gather{,_nax}`,
//!   and `.kg_ops_mlx_all_gemv` (`gemv_gather`, `gemv_t_gather`, `gemv_wide_gather`)

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const stock_route = @import("stock_route.zig");

pub const FloatDType = stock_route.FloatDType;
pub const KernelName = stock_route.KernelName;
pub const GemmParams = stock_route.GemmParams;
pub const MAX_DIMS: usize = ext.types.MAX_DIMS;

fn typeToName(dt: FloatDType) []const u8 {
    return switch (dt) {
        .float16 => "float16",
        .bfloat16 => "bfloat16",
        .float32 => "float32",
    };
}

pub const MaskKind = enum {
    nomask,
    bool_,
    float16,
    bfloat16,
    float32,
    pub fn fromOptDType(dt: ?ext.DType) ?MaskKind {
        const d = dt orelse return .nomask;
        return switch (d) {
            .bool_ => .bool_,
            .float16 => .float16,
            .bfloat16 => .bfloat16,
            .float32 => .float32,
            else => null,
        };
    }

    pub fn name(self: MaskKind) []const u8 {
        return switch (self) {
            .nomask => "nomask",
            .bool_ => "bool_",
            .float16 => "float16",
            .bfloat16 => "bfloat16",
            .float32 => "float32",
        };
    }
};

/// 1:1 port of `GEMM_TPARAM_MACRO(devc)` (`matmul.cpp:91-166`) for real float types.
pub const SteelTile = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
};

pub fn steelTileForDev(
    devc: u8,
    dtype: FloatDType,
    transpose_a: bool,
    transpose_b: bool,
    m: u32,
    n: u32,
    k: u32,
    batch_size_out: u64,
) SteelTile {
    var bm: u32 = 64;
    var bn: u32 = 64;
    var bk: u32 = 16;
    var wm: u32 = 2;
    var wn: u32 = 2;

    if (devc == 'g' or devc == 'p') {
        if (!transpose_a and transpose_b) {
            bm = 64;
            bn = 32;
            bk = 32;
            wm = 2;
            wn = 2;
        } else if (dtype != .float32) {
            bm = 64;
            bn = 64;
            bk = 16;
            wm = 1;
            wn = 2;
        }
    } else if (devc == 'd') {
        const out_elems: u64 = batch_size_out * @as(u64, m) * @as(u64, n);
        if (out_elems >= (@as(u64, 1) << 20)) {
            if (dtype != .float32) {
                if (2 * @as(u64, @max(m, n)) > k) {
                    bm = 64;
                    bn = 64;
                    bk = 16;
                    wm = 1;
                    wn = 2;
                } else if (!transpose_a and transpose_b) {
                    bm = 64;
                    bn = 32;
                    bk = 32;
                    wm = 2;
                    wn = 2;
                } else {
                    bm = 32;
                    bn = 64;
                    bk = 16;
                    wm = 1;
                    wn = 2;
                }
            }
        } else {
            if (dtype != .float32) {
                if (!transpose_a and transpose_b) {
                    bm = 64;
                    bn = 32;
                    bk = 32;
                    wm = 2;
                    wn = 2;
                } else {
                    bm = 64;
                    bn = 64;
                    bk = 16;
                    wm = 1;
                    wn = 2;
                }
            } else {
                if (!transpose_a and transpose_b) {
                    bm = 32;
                    bn = 64;
                    bk = 16;
                    wm = 1;
                    wn = 2;
                } else {
                    bm = 64;
                    bn = 32;
                    bk = 32;
                    wm = 2;
                    wn = 2;
                }
            }
        }
    } else {
        if (dtype != .float32) {
            if (2 * @as(u64, @max(m, n)) > k) {
                bm = 64;
                bn = 64;
                bk = 16;
                wm = 1;
                wn = 2;
            } else if (!transpose_a and transpose_b) {
                bm = 64;
                bn = 32;
                bk = 32;
                wm = 2;
                wn = 2;
            } else {
                bm = 32;
                bn = 64;
                bk = 16;
                wm = 1;
                wn = 2;
            }
        }
    }
    return .{ .bm = bm, .bn = bn, .bk = bk, .wm = wm, .wn = wn };
}

fn stridedArg(comptime K: type, role: op_contract.OperandRole, required: bool, dtypes: op_contract.DTypeSet) op_contract.ArgContract(K) {
    return .{
        .role = role,
        .required = required,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.strided),
        .extent = .at_least,
        .in_place_with = null,
    };
}

fn contigArg(comptime K: type, role: op_contract.OperandRole, required: bool, dtypes: op_contract.DTypeSet) op_contract.ArgContract(K) {
    return .{
        .role = role,
        .required = required,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = .exact,
        .in_place_with = null,
    };
}

const FLOAT_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .float16, .bfloat16, .float32 });
const MASK_DTYPES = op_contract.DTypeSet.fromSlice(&.{ .bool_, .float16, .bfloat16, .float32 });

// ============================================================================
// 1. SegmentedMM (`mlx/backend/metal/matmul.cpp:3008-3209`)
// ============================================================================

pub const SegmentedMmCall = struct {
    dtype: FloatDType,
    m: u32,
    n: u32,
    k: u32,
    batch_size_out: u32,
    transpose_a: bool,
    transpose_b: bool,
    segments_contiguous: bool,
    supports_nax: bool,
    enable_tf32: bool = true,
    arch_size: u8,
};

pub const SegmentedMmPlan = struct {
    unit: metal_units.UnitId,
    use_nax: bool,
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    segments_contiguous: bool,
    align_m: bool,
    align_n: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    pub fn fnConstants(self: SegmentedMmPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        fc.putBool(199, self.segments_contiguous) catch unreachable;
        fc.putBool(200, self.align_m) catch unreachable;
        fc.putBool(201, self.align_n) catch unreachable;
        return fc;
    }
};

/// 1:1 port of `segmented_mm` (`matmul.cpp:3051-3165`).
pub fn planSegmentedMm(call: SegmentedMmCall) SegmentedMmPlan {
    const use_nax = call.supports_nax and (call.enable_tf32 or call.dtype != .float32);
    const tile: SteelTile = if (use_nax) blk: {
        const avg_k: u32 = call.k / @max(call.batch_size_out, 1);
        const bk: u32 = if (avg_k >= 256) 256 else if (avg_k >= 128) 128 else 64;
        break :blk .{ .bm = 64, .bn = 64, .bk = bk, .wm = 2, .wn = 2 };
    } else steelTileForDev(
        call.arch_size,
        call.dtype,
        call.transpose_a,
        call.transpose_b,
        call.m,
        call.n,
        call.k,
        call.batch_size_out,
    );

    const align_m = (call.m % tile.bm) == 0;
    const align_n = (call.n % tile.bn) == 0;
    const tiles_n = root.types.ceilDiv(call.n, tile.bn);
    const tiles_m = root.types.ceilDiv(call.m, tile.bm);
    const grid: [3]u32 = if (use_nax and tile.bk == 64)
        .{ call.batch_size_out, tiles_n, tiles_m }
    else
        .{ tiles_n, tiles_m, call.batch_size_out };

    const ta: u8 = if (call.transpose_a) 't' else 'n';
    const tb: u8 = if (call.transpose_b) 't' else 'n';
    const tn = typeToName(call.dtype);
    const kname = if (use_nax)
        KernelName.print("steel_segmented_mm_nax_{c}{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
            ta, tb, tn, tn, tile.bm, tile.bn, tile.bk, tile.wm, tile.wn,
        })
    else
        KernelName.print("steel_segmented_mm_{c}{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
            ta, tb, tn, tn, tile.bm, tile.bn, tile.bk, tile.wm, tile.wn,
        });

    return .{
        .unit = if (use_nax) .kg_ops_mlx_steel_gemm_segmented_nax else .kg_ops_mlx_steel_gemm_segmented,
        .use_nax = use_nax,
        .bm = tile.bm,
        .bn = tile.bn,
        .bk = tile.bk,
        .wm = tile.wm,
        .wn = tile.wn,
        .segments_contiguous = call.segments_contiguous,
        .align_m = align_m,
        .align_n = align_n,
        .grid = grid,
        .group_dims = .{ 32, tile.wn, tile.wm },
        .kernel_name = kname,
    };
}

const SegArg = enum { a, b, segments, out };
const SegRoute = enum { plain, nax };
const SegDims = struct { m: u32, n: u32, k: u32, batch: u32, dtype: FloatDType };

fn segDims(facts: *const op_contract.Facts(SegArg), d: SegDims) op_contract.Error!op_contract.Need(SegArg, SegDims) {
    if (d.m == 0 or d.n == 0 or d.k == 0 or d.batch == 0) return error.InvalidShape;
    const expected = d.dtype.toDType();
    if (facts.get(.a).?.dtype != expected or facts.get(.b).?.dtype != expected or facts.get(.out).?.dtype != expected) {
        return error.InvalidDType;
    }
    const seg_dt = facts.get(.segments).?.dtype;
    if (seg_dt != .uint32 and seg_dt != .int32) return error.InvalidDType;
    return .{ .dims = d, .elems = .init(.{
        .a = 1,
        .b = 1,
        .segments = 1,
        .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(d.batch, d.m), d.n),
    }) };
}

const SEG_PLAIN_KERNELS: [60][:0]const u8 = blk: {
    @setEvalBranchQuota(500_000);
    var out: [60][:0]const u8 = undefined;
    const dts = [_][]const u8{ "float16", "bfloat16", "float32" };
    const trs = [_][]const u8{ "nn", "nt", "tn", "tt" };
    const tiles = [_][5]u32{
        .{ 64, 64, 16, 2, 2 },
        .{ 64, 64, 16, 1, 2 },
        .{ 64, 32, 32, 2, 2 },
        .{ 32, 64, 16, 1, 2 },
        .{ 32, 32, 16, 2, 2 },
    };
    var i: usize = 0;
    for (dts) |dt| {
        for (tiles) |t| {
            for (trs) |tr| {
                out[i] = std.fmt.comptimePrint("steel_segmented_mm_{s}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
                    tr, dt, dt, t[0], t[1], t[2], t[3], t[4],
                });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const SEG_NAX_KERNELS: [36][:0]const u8 = blk: {
    @setEvalBranchQuota(500_000);
    var out: [36][:0]const u8 = undefined;
    const dts = [_][]const u8{ "float16", "bfloat16", "float32" };
    const trs = [_][]const u8{ "nn", "nt", "tn", "tt" };
    const bks = [_]u32{ 64, 128, 256 };
    var i: usize = 0;
    for (dts) |dt| {
        for (bks) |bk| {
            for (trs) |tr| {
                out[i] = std.fmt.comptimePrint("steel_segmented_mm_nax_{s}_{s}_{s}_bm64_bn64_bk{d}_wm2_wn2", .{
                    tr, dt, dt, bk,
                });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

pub const seg_contract: op_contract.OpContract(SegArg, SegRoute, SegDims, SegDims) = .{
    .args = .init(.{
        .a = stridedArg(SegRoute, .buffer_ro, true, FLOAT_DTYPES),
        .b = stridedArg(SegRoute, .buffer_ro, true, FLOAT_DTYPES),
        .segments = stridedArg(SegRoute, .buffer_ro, true, op_contract.DTypeSet.fromSlice(&.{ .uint32, .int32 })),
        .out = contigArg(SegRoute, .buffer_wo, true, FLOAT_DTYPES),
    }),
    .kernels = .init(.{
        .plain = &SEG_PLAIN_KERNELS,
        .nax = &SEG_NAX_KERNELS,
    }),
    .dims = segDims,
};

pub fn encodeSegmentedMm(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: SegmentedMmPlan,
    dtype: FloatDType,
    a: ext.Tensor,
    b: ext.Tensor,
    segments: ext.Tensor,
    out: ext.Tensor,
    m: u32,
    n: u32,
    k: u32,
    lda: i32,
    ldb: i32,
    batch_size_out: u32,
) ext.Error!void {
    const facts: op_contract.Facts(SegArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .segments = segments.facts(),
        .out = out.facts(),
    });
    const route: SegRoute = if (plan.use_nax) .nax else .plain;
    const v = try op_contract.validate(&seg_contract, route, &facts, .{
        .m = m,
        .n = n,
        .k = k,
        .batch = batch_size_out,
        .dtype = dtype,
    });
    const fc = plan.fnConstants();
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(plan.unit).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
        &fc,
    );
    const params: GemmParams = .{
        .M = @intCast(m),
        .N = @intCast(n),
        .K = @intCast(k),
        .lda = lda,
        .ldb = ldb,
        .ldd = @intCast(n),
        .tiles_n = @intCast(root.types.ceilDiv(n, plan.bn)),
        .tiles_m = @intCast(root.types.ceilDiv(m, plan.bm)),
        .batch_stride_a = 0,
        .batch_stride_b = 0,
        .batch_stride_d = @as(i64, m) * @as(i64, n),
        .swizzle_log = 0,
        .gemm_k_iterations_aligned = 0,
        .batch_ndim = 0,
    };
    try enc.bindSpecializedPipeline(v.ticket(), pso, &fc);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensorReadOnly(segments, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(GemmParams, &params, 4);
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.group_dims);
}

// ============================================================================
// 2. BlockMaskedMM + gemv_masked (`mlx/backend/metal/matmul.cpp:1873-2279`)
// ============================================================================

pub const BlockMaskedCall = struct {
    dtype: FloatDType,
    block_size: u32, // 32 or 64
    out_mask: MaskKind,
    op_mask: MaskKind,
    m: u32,
    n: u32,
    k: u32,
    transpose_a: bool,
    transpose_b: bool,
    batch_ndim: u32, // >= 1 (`{1}` for 2-D)
    batch_size_out: u32,
};

pub const GemvMaskedPlan = struct {
    is_b_matrix: bool,
    transpose_mat: bool,
    in_vector_len: u32,
    out_vector_len: u32,
    bm: u32,
    bn: u32,
    sm: u32,
    sn: u32,
    tm: u32,
    tn: u32,
    contiguous_kernel: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
};

pub const SteelMaskedPlan = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    mn_aligned: bool,
    k_aligned: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
};

pub const BlockMaskedPlan = union(enum) {
    gemv_masked: GemvMaskedPlan,
    steel_masked: SteelMaskedPlan,
};

/// 1:1 port of `BlockMaskedMM::eval_gpu` (`matmul.cpp:1968-2210`).
pub fn planBlockMaskedMm(call: BlockMaskedCall) BlockMaskedPlan {
    const dt_name = typeToName(call.dtype);
    const out_mask_nm = call.out_mask.name();
    const op_mask_nm = call.op_mask.name();

    if (@min(call.m, call.n) == 1) {
        const is_b_matrix = call.n != 1;
        const transpose_mat = if (is_b_matrix) !call.transpose_b else call.transpose_a;
        const out_vector_len = if (is_b_matrix) call.n else call.m;
        const contiguous_kernel = (call.batch_ndim == 1);

        var tm: u32 = 4;
        var tn: u32 = 4;
        var sm: u32 = 1;
        var sn: u32 = 32;
        var bm: u32 = 1;
        var bn: u32 = 1;
        var n_out_per_tgp: u32 = 1;

        if (transpose_mat) {
            sm = 8;
            sn = 4;
            bm = 1;
            bn = if (call.block_size == 64 and out_vector_len >= 2048) 4 else 2;
            tm = if (call.block_size == 32) 4 else 8;
            tn = if (out_vector_len < 4) 1 else 4;
            // `gemv_masked.metal:68-73`: tn=1 instantiations use bn=1 (bn*sn*tn = 4 >= out_vector_len).
            if (tn == 1) bn = 1;
            n_out_per_tgp = bn * sn * tn;
        } else {
            if (call.block_size == 32) {
                sm = 4;
                sn = 8;
                bm = 2;
            } else {
                sm = 2;
                sn = 16;
                bm = if (out_vector_len >= 512) 4 else 2;
            }
            tm = if (out_vector_len < 4) 1 else 4;
            // `gemv_masked.metal:35-40`: bm=4 is only instantiated for tm=4.
            if (tm == 1) bm = 2;
            n_out_per_tgp = bm * sm * tm;
        }

        const n_tgp = root.types.ceilDiv(out_vector_len, n_out_per_tgp);
        const kname = if (transpose_mat)
            KernelName.print("gemv_t_outmask_{s}_opmask_{s}_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_nc{d}", .{
                out_mask_nm, op_mask_nm, dt_name, bm, bn, sm, sn, tm, tn, @intFromBool(!contiguous_kernel),
            })
        else
            KernelName.print("gemv_outmask_{s}_opmask_{s}_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_nc{d}", .{
                out_mask_nm, op_mask_nm, dt_name, bm, bn, sm, sn, tm, tn, @intFromBool(!contiguous_kernel),
            });

        return .{ .gemv_masked = .{
            .is_b_matrix = is_b_matrix,
            .transpose_mat = transpose_mat,
            .in_vector_len = call.k,
            .out_vector_len = out_vector_len,
            .bm = bm,
            .bn = bn,
            .sm = sm,
            .sn = sn,
            .tm = tm,
            .tn = tn,
            .contiguous_kernel = contiguous_kernel,
            .grid = .{ n_tgp, 1, call.batch_size_out },
            .group_dims = .{ 32, bn, bm },
            .kernel_name = kname,
        } };
    }

    const bm: u32 = call.block_size;
    const bn: u32 = call.block_size;
    const bk: u32 = 16;
    const wm: u32 = 2;
    const wn: u32 = 2;
    const mn_aligned = (call.m % bm == 0) and (call.n % bn == 0);
    const k_aligned = (call.k % bk == 0);
    const ta: u8 = if (call.transpose_a) 't' else 'n';
    const tb: u8 = if (call.transpose_b) 't' else 'n';
    const kname = KernelName.print(
        "steel_gemm_block_outmask_{s}_opmask_{s}_{c}{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_MN_{c}aligned_K_{c}aligned",
        .{
            out_mask_nm,
            op_mask_nm,
            ta,
            tb,
            dt_name,
            dt_name,
            bm,
            bn,
            bk,
            wm,
            wn,
            if (mn_aligned) @as(u8, 't') else @as(u8, 'n'),
            if (k_aligned) @as(u8, 't') else @as(u8, 'n'),
        },
    );
    return .{ .steel_masked = .{
        .bm = bm,
        .bn = bn,
        .bk = bk,
        .wm = wm,
        .wn = wn,
        .mn_aligned = mn_aligned,
        .k_aligned = k_aligned,
        .grid = .{ root.types.ceilDiv(call.n, bn), root.types.ceilDiv(call.m, bm), call.batch_size_out },
        .group_dims = .{ 32, wn, wm },
        .kernel_name = kname,
    } };
}

const MaskedArg = enum { a, b, out_mask, lhs_mask, rhs_mask, out };
const MaskedSingleRoute = enum { k };
const MaskedDims = struct { m: u32, n: u32, k: u32, batch: u32, dtype: FloatDType };

fn maskedDims(facts: *const op_contract.Facts(MaskedArg), d: MaskedDims) op_contract.Error!op_contract.Need(MaskedArg, MaskedDims) {
    if (d.m == 0 or d.n == 0 or d.k == 0 or d.batch == 0) return error.InvalidShape;
    const expected = d.dtype.toDType();
    if (facts.get(.a).?.dtype != expected or facts.get(.b).?.dtype != expected or facts.get(.out).?.dtype != expected) {
        return error.InvalidDType;
    }
    return .{ .dims = d, .elems = .init(.{
        .a = 1,
        .b = 1,
        .out_mask = if (facts.get(.out_mask) != null) 1 else 0,
        .lhs_mask = if (facts.get(.lhs_mask) != null) 1 else 0,
        .rhs_mask = if (facts.get(.rhs_mask) != null) 1 else 0,
        .out = try op_contract.checkedMulU64(try op_contract.checkedMulU64(d.batch, d.m), d.n),
    }) };
}

fn maskedGemvKernels(comptime dt: []const u8) [176][:0]const u8 {
    @setEvalBranchQuota(2_000_000);
    var out: [176][:0]const u8 = undefined;
    const gemv_blocks = [_][6]u32{
        .{ 2, 1, 4, 8, 1, 4 },
        .{ 2, 1, 4, 8, 4, 4 },
        .{ 2, 1, 2, 16, 1, 4 },
        .{ 2, 1, 2, 16, 4, 4 },
        .{ 4, 1, 2, 16, 4, 4 },
    };
    const gemvt_blocks = [_][6]u32{
        .{ 1, 1, 8, 4, 4, 1 },
        .{ 1, 2, 8, 4, 4, 4 },
        .{ 1, 1, 8, 4, 8, 1 },
        .{ 1, 1, 8, 4, 8, 4 },
        .{ 1, 2, 8, 4, 8, 4 },
        .{ 1, 4, 8, 4, 8, 4 },
    };
    const mask_pairs = [_][2][]const u8{
        .{ "bool_", "bool_" },
        .{ dt, dt },
        .{ "bool_", dt },
        .{ dt, "bool_" },
        .{ "nomask", dt },
        .{ "nomask", "bool_" },
        .{ "bool_", "nomask" },
        .{ dt, "nomask" },
    };
    var i: usize = 0;
    for (gemv_blocks) |b| {
        for ([_]u32{ 0, 1 }) |nc| {
            for (mask_pairs) |mp| {
                out[i] = std.fmt.comptimePrint("gemv_outmask_{s}_opmask_{s}_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_nc{d}", .{
                    mp[0], mp[1], dt, b[0], b[1], b[2], b[3], b[4], b[5], nc,
                });
                i += 1;
            }
        }
    }
    for (gemvt_blocks) |b| {
        for ([_]u32{ 0, 1 }) |nc| {
            for (mask_pairs) |mp| {
                out[i] = std.fmt.comptimePrint("gemv_t_outmask_{s}_opmask_{s}_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}_nc{d}", .{
                    mp[0], mp[1], dt, b[0], b[1], b[2], b[3], b[4], b[5], nc,
                });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    return out;
}

const MASKED_GEMV_F32 = maskedGemvKernels("float32");
const MASKED_GEMV_F16 = maskedGemvKernels("float16");
const MASKED_GEMV_BF16 = maskedGemvKernels("bfloat16");

fn maskedSteelKernels(comptime dt: []const u8, comptime bs: u32) [128][:0]const u8 {
    @setEvalBranchQuota(2_000_000);
    var out: [128][:0]const u8 = undefined;
    const trs = [_][]const u8{ "nn", "nt", "tn", "tt" };
    const mask_pairs = [_][2][]const u8{
        .{ "bool_", "bool_" },
        .{ dt, dt },
        .{ "bool_", dt },
        .{ dt, "bool_" },
        .{ "nomask", "bool_" },
        .{ "nomask", dt },
        .{ "bool_", "nomask" },
        .{ dt, "nomask" },
    };
    var i: usize = 0;
    for (trs) |tr| {
        for ([_]u8{ 't', 'n' }) |mna| {
            for ([_]u8{ 't', 'n' }) |ka| {
                for (mask_pairs) |mp| {
                    out[i] = std.fmt.comptimePrint(
                        "steel_gemm_block_outmask_{s}_opmask_{s}_{s}_{s}_{s}_bm{d}_bn{d}_bk16_wm2_wn2_MN_{c}aligned_K_{c}aligned",
                        .{ mp[0], mp[1], tr, dt, dt, bs, bs, mna, ka },
                    );
                    i += 1;
                }
            }
        }
    }
    std.debug.assert(i == out.len);
    return out;
}

const MASKED_STEEL32_F32 = maskedSteelKernels("float32", 32);
const MASKED_STEEL64_F32 = maskedSteelKernels("float32", 64);
const MASKED_STEEL32_F16 = maskedSteelKernels("float16", 32);
const MASKED_STEEL64_F16 = maskedSteelKernels("float16", 64);
const MASKED_STEEL32_BF16 = maskedSteelKernels("bfloat16", 32);
const MASKED_STEEL64_BF16 = maskedSteelKernels("bfloat16", 64);

fn maskedContract(comptime kernels: []const [:0]const u8) op_contract.OpContract(MaskedArg, MaskedSingleRoute, MaskedDims, MaskedDims) {
    return .{
        .args = .init(.{
            .a = stridedArg(MaskedSingleRoute, .buffer_ro, true, FLOAT_DTYPES),
            .b = stridedArg(MaskedSingleRoute, .buffer_ro, true, FLOAT_DTYPES),
            .out_mask = stridedArg(MaskedSingleRoute, .buffer_ro, false, MASK_DTYPES),
            .lhs_mask = stridedArg(MaskedSingleRoute, .buffer_ro, false, MASK_DTYPES),
            .rhs_mask = stridedArg(MaskedSingleRoute, .buffer_ro, false, MASK_DTYPES),
            .out = contigArg(MaskedSingleRoute, .buffer_wo, true, FLOAT_DTYPES),
        }),
        .kernels = .initFill(kernels),
        .dims = maskedDims,
    };
}

pub const masked_gemv_f32_contract = maskedContract(&MASKED_GEMV_F32);
pub const masked_gemv_f16_contract = maskedContract(&MASKED_GEMV_F16);
pub const masked_gemv_bf16_contract = maskedContract(&MASKED_GEMV_BF16);
pub const masked_steel32_f32_contract = maskedContract(&MASKED_STEEL32_F32);
pub const masked_steel64_f32_contract = maskedContract(&MASKED_STEEL64_F32);
pub const masked_steel32_f16_contract = maskedContract(&MASKED_STEEL32_F16);
pub const masked_steel64_f16_contract = maskedContract(&MASKED_STEEL64_F16);
pub const masked_steel32_bf16_contract = maskedContract(&MASKED_STEEL32_BF16);
pub const masked_steel64_bf16_contract = maskedContract(&MASKED_STEEL64_BF16);

pub const BlockMaskedEncodeArgs = struct {
    dtype: FloatDType,
    m: u32,
    n: u32,
    k: u32,
    lda: i32,
    ldb: i32,
    batch_ndim: u32,
    batch_size_out: u32,
    batch_shape: [MAX_DIMS]i32,
    a_bstrides: [MAX_DIMS]i64,
    b_bstrides: [MAX_DIMS]i64,
    out_mask_bstrides: [MAX_DIMS]i64,
    lhs_mask_bstrides: [MAX_DIMS]i64,
    rhs_mask_bstrides: [MAX_DIMS]i64,
    /// Two last-dim strides `(stride[-1], stride[-2])` for each mask (matching `matmul.cpp:2220-2240`).
    out_mask_mat_strides: [2]i32 = .{ 0, 0 },
    lhs_mask_mat_strides: [2]i32 = .{ 0, 0 },
    rhs_mask_mat_strides: [2]i32 = .{ 0, 0 },
    /// For `gemv_masked`: `(stride_primary, stride_secondary)` per active mask (`matmul.cpp:2045-2099`).
    gemv_mask_strides: [6]i32 = .{ 0, 0, 0, 0, 0, 0 },
    gemv_mask_strides_len: usize = 0,
};

pub fn encodeBlockMaskedMm(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: BlockMaskedPlan,
    a: ext.Tensor,
    b: ext.Tensor,
    out_mask: ?ext.Tensor,
    lhs_mask: ?ext.Tensor,
    rhs_mask: ?ext.Tensor,
    out: ext.Tensor,
    ea: BlockMaskedEncodeArgs,
) ext.Error!void {
    const facts: op_contract.Facts(MaskedArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .out_mask = if (out_mask) |t| t.facts() else null,
        .lhs_mask = if (lhs_mask) |t| t.facts() else null,
        .rhs_mask = if (rhs_mask) |t| t.facts() else null,
        .out = out.facts(),
    });
    const md: MaskedDims = .{
        .m = ea.m,
        .n = ea.n,
        .k = ea.k,
        .batch = ea.batch_size_out,
        .dtype = ea.dtype,
    };
    const v = switch (plan) {
        .gemv_masked => switch (ea.dtype) {
            .float32 => try op_contract.validate(&masked_gemv_f32_contract, .k, &facts, md),
            .float16 => try op_contract.validate(&masked_gemv_f16_contract, .k, &facts, md),
            .bfloat16 => try op_contract.validate(&masked_gemv_bf16_contract, .k, &facts, md),
        },
        .steel_masked => |sp| if (sp.bm == 32) switch (ea.dtype) {
            .float32 => try op_contract.validate(&masked_steel32_f32_contract, .k, &facts, md),
            .float16 => try op_contract.validate(&masked_steel32_f16_contract, .k, &facts, md),
            .bfloat16 => try op_contract.validate(&masked_steel32_bf16_contract, .k, &facts, md),
        } else switch (ea.dtype) {
            .float32 => try op_contract.validate(&masked_steel64_f32_contract, .k, &facts, md),
            .float16 => try op_contract.validate(&masked_steel64_f16_contract, .k, &facts, md),
            .bfloat16 => try op_contract.validate(&masked_steel64_bf16_contract, .k, &facts, md),
        },
    };
    const bn_u: usize = @intCast(ea.batch_ndim);
    const has_out_mask = out_mask != null;
    const has_op_mask = lhs_mask != null and rhs_mask != null;

    switch (plan) {
        .gemv_masked => |gp| {
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                ctx.dev,
                .msl,
                metal_units.get(.kg_ops_mlx_gemv_masked).source,
                gp.kernel_name.sliceZ(),
                .mlx_stock,
                &.none,
            );
            try enc.bindPipeline(v.ticket(), pso);
            const mat_t = if (gp.is_b_matrix) b else a;
            const vec_t = if (gp.is_b_matrix) a else b;
            const mat_ld: i32 = if (gp.is_b_matrix) ea.ldb else ea.lda;
            const bstr_mat = if (gp.is_b_matrix) ea.b_bstrides else ea.a_bstrides;
            const bstr_vec = if (gp.is_b_matrix) ea.a_bstrides else ea.b_bstrides;

            try enc.setTensorReadOnly(mat_t, 0);
            try enc.setTensorReadOnly(vec_t, 1);
            try enc.setTensor(out, 3);
            const in_len: i32 = @intCast(gp.in_vector_len);
            const out_len: i32 = @intCast(gp.out_vector_len);
            const bnd: i32 = @intCast(ea.batch_ndim);
            try enc.setValue(i32, &in_len, 4);
            try enc.setValue(i32, &out_len, 5);
            try enc.setValue(i32, &mat_ld, 6);
            try enc.setValue(i32, &bnd, 9);
            try setSliceBytes(enc, ea.batch_shape[0..bn_u], 10);
            try setSliceBytes(enc, bstr_vec[0..bn_u], 11);
            try setSliceBytes(enc, bstr_mat[0..bn_u], 12);

            var mask_bstr: [3 * MAX_DIMS]i64 = undefined;
            var mb_len: usize = 0;
            if (out_mask) |om| {
                try enc.setTensorReadOnly(om, 20);
                @memcpy(mask_bstr[mb_len .. mb_len + bn_u], ea.out_mask_bstrides[0..bn_u]);
                mb_len += bn_u;
            }
            if (has_op_mask) {
                const mat_mask = if (gp.is_b_matrix) rhs_mask.? else lhs_mask.?;
                const vec_mask = if (gp.is_b_matrix) lhs_mask.? else rhs_mask.?;
                const mat_mb = if (gp.is_b_matrix) ea.rhs_mask_bstrides else ea.lhs_mask_bstrides;
                const vec_mb = if (gp.is_b_matrix) ea.lhs_mask_bstrides else ea.rhs_mask_bstrides;
                try enc.setTensorReadOnly(mat_mask, 21);
                try enc.setTensorReadOnly(vec_mask, 22);
                @memcpy(mask_bstr[mb_len .. mb_len + bn_u], mat_mb[0..bn_u]);
                mb_len += bn_u;
                @memcpy(mask_bstr[mb_len .. mb_len + bn_u], vec_mb[0..bn_u]);
                mb_len += bn_u;
            }
            if (ea.gemv_mask_strides_len > 0) {
                try setSliceBytes(enc, ea.gemv_mask_strides[0..ea.gemv_mask_strides_len], 23);
            }
            if (mb_len > 0) {
                try setSliceBytes(enc, mask_bstr[0..mb_len], 24);
            }
            try enc.launchThreadgroups(v.ticket(), gp.grid, gp.group_dims);
        },
        .steel_masked => |sp| {
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                ctx.dev,
                .msl,
                metal_units.get(.kg_ops_mlx_steel_gemm_masked).source,
                sp.kernel_name.sliceZ(),
                .mlx_stock,
                &.none,
            );
            try enc.bindPipeline(v.ticket(), pso);
            const params: GemmParams = .{
                .M = @intCast(ea.m),
                .N = @intCast(ea.n),
                .K = @intCast(ea.k),
                .lda = ea.lda,
                .ldb = ea.ldb,
                .ldd = @intCast(ea.n),
                .tiles_n = @intCast(root.types.ceilDiv(ea.n, sp.bn)),
                .tiles_m = @intCast(root.types.ceilDiv(ea.m, sp.bm)),
                .batch_stride_a = ea.a_bstrides[bn_u - 1],
                .batch_stride_b = ea.b_bstrides[bn_u - 1],
                .batch_stride_d = @as(i64, ea.m) * @as(i64, ea.n),
                .swizzle_log = 0,
                .gemm_k_iterations_aligned = @intCast(ea.k / sp.bk),
                .batch_ndim = @intCast(ea.batch_ndim),
            };
            var all_bstr: [5 * MAX_DIMS]i64 = undefined;
            var ab_len: usize = 0;
            @memcpy(all_bstr[ab_len .. ab_len + bn_u], ea.a_bstrides[0..bn_u]);
            ab_len += bn_u;
            @memcpy(all_bstr[ab_len .. ab_len + bn_u], ea.b_bstrides[0..bn_u]);
            ab_len += bn_u;

            var mstr: [6]i32 = undefined;
            var ms_len: usize = 0;
            if (out_mask) |om| {
                try enc.setTensorReadOnly(om, 10);
                @memcpy(all_bstr[ab_len .. ab_len + bn_u], ea.out_mask_bstrides[0..bn_u]);
                ab_len += bn_u;
                mstr[ms_len] = ea.out_mask_mat_strides[0];
                mstr[ms_len + 1] = ea.out_mask_mat_strides[1];
                ms_len += 2;
            }
            if (has_op_mask) {
                try enc.setTensorReadOnly(lhs_mask.?, 11);
                try enc.setTensorReadOnly(rhs_mask.?, 12);
                @memcpy(all_bstr[ab_len .. ab_len + bn_u], ea.lhs_mask_bstrides[0..bn_u]);
                ab_len += bn_u;
                @memcpy(all_bstr[ab_len .. ab_len + bn_u], ea.rhs_mask_bstrides[0..bn_u]);
                ab_len += bn_u;
                mstr[ms_len] = ea.lhs_mask_mat_strides[0];
                mstr[ms_len + 1] = ea.lhs_mask_mat_strides[1];
                mstr[ms_len + 2] = ea.rhs_mask_mat_strides[0];
                mstr[ms_len + 3] = ea.rhs_mask_mat_strides[1];
                ms_len += 4;
            }
            _ = has_out_mask;

            try enc.setTensorReadOnly(a, 0);
            try enc.setTensorReadOnly(b, 1);
            try enc.setTensor(out, 3);
            try enc.setValue(GemmParams, &params, 4);
            try setSliceBytes(enc, ea.batch_shape[0..bn_u], 6);
            try setSliceBytes(enc, all_bstr[0..ab_len], 7);
            if (ms_len > 0) {
                try setSliceBytes(enc, mstr[0..ms_len], 13);
            }
            try enc.launchThreadgroups(v.ticket(), sp.grid, sp.group_dims);
        },
    }
}

// ============================================================================
// 3. GatherMM (`mlx/backend/metal/matmul.cpp:2281-3007`)
// ============================================================================

pub const GatherMmRhsPlan = struct {
    unit: metal_units.UnitId,
    use_nax: bool,
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    align_n: bool,
    align_k: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    pub fn fnConstants(self: GatherMmRhsPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        fc.putBool(201, self.align_n) catch unreachable;
        fc.putBool(202, self.align_k) catch unreachable;
        return fc;
    }
};

pub const GatherMvPlan = struct {
    is_mv: bool, // false: M==1 (vec=a, mat=b); true: N==1 (mat=a, vec=b)
    transpose_mat: bool,
    in_vector_len: u32,
    out_vector_len: u32,
    bm: u32,
    bn: u32,
    sm: u32,
    sn: u32,
    tm: u32,
    tn: u32,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
};

pub const GatherMmWidePlan = struct {
    vecs_per_tg: u32,
    k_lanes: u32,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    pub fn fnConstants(self: GatherMmWidePlan) root.FnConstants {
        _ = self;
        var fc: root.FnConstants = .{};
        fc.putBool(1, false) catch unreachable; // gemv_wide_do_axpby = false (`matmul.cpp:2774`)
        return fc;
    }
};

/// 1:1 port of `gather_mm_wide` config check (`matmul.cpp:2729-2776`), delegating to
/// `stock_route.routeGemvWide`.
pub fn planGatherMmWide(
    dtype: FloatDType,
    m: u32,
    n: u32,
    k: u32,
    batch_size_out: u32,
    ldb: i32,
    lda: i32,
    b_offset: usize,
    a_offset: usize,
    a_batch_strides: []const i64,
    b_batch_strides: []const i64,
    arch_gen: u32,
) ?GatherMmWidePlan {
    for (a_batch_strides) |s| if (@rem(s, 4) != 0) return null;
    for (b_batch_strides) |s| if (@rem(s, 4) != 0) return null;
    const base = stock_route.routeGemvWide(.{
        .dtype = dtype,
        .m = std.math.cast(i32, m) orelse return null,
        .n = std.math.cast(i32, n) orelse return null,
        .k = std.math.cast(i32, k) orelse return null,
        .batch = .one,
        .batch_size = batch_size_out,
        .ldb = ldb,
        .lda = lda,
        .b_offset = b_offset,
        .a_offset = a_offset,
        .arch_gen = arch_gen,
        .has_c = false,
    }) orelse return null;
    return .{
        .vecs_per_tg = base.vecs_per_tg,
        .k_lanes = base.k_lanes,
        .grid = base.grid,
        .group_dims = base.group_dims,
        .kernel_name = KernelName.print("gemv_wide_gather_{s}_nv{d}_kl{d}", .{
            typeToName(dtype), base.vecs_per_tg, base.k_lanes,
        }),
    };
}

pub const GatherMmSteelPlan = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    wm: u32,
    wn: u32,
    has_batch: bool,
    align_m: bool,
    align_n: bool,
    align_k: bool,
    grid: [3]u32,
    group_dims: [3]u32,
    kernel_name: KernelName,
    pub fn fnConstants(self: GatherMmSteelPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        fc.putBool(10, self.has_batch) catch unreachable;
        fc.putBool(200, self.align_m) catch unreachable;
        fc.putBool(201, self.align_n) catch unreachable;
        fc.putBool(202, self.align_k) catch unreachable;
        return fc;
    }
};

/// 1:1 port of `gather_mm_rhs` / `gather_mm_rhs_nax` (`matmul.cpp:2281-2548`).
pub fn planGatherMmRhs(
    dtype: FloatDType,
    m_total: u32,
    n: u32,
    k: u32,
    num_groups: u32,
    transpose_b: bool,
    supports_nax: bool,
    enable_tf32: bool,
) GatherMmRhsPlan {
    const use_nax = supports_nax and (enable_tf32 or dtype != .float32);
    const tn = typeToName(dtype);
    const tb: u8 = if (transpose_b) 't' else 'n';
    if (use_nax) {
        const avg: u32 = m_total / @max(num_groups, 1);
        const bm: u32 = if (avg > 48) 64 else if (avg > 24) 32 else 16;
        const wm: u32 = if (avg > 48) 2 else 1;
        const bn: u32 = 128;
        const bk: u32 = 128;
        const wn: u32 = 4;
        const tiles_m: u32 = @min(m_total, root.types.ceilDiv(m_total, bm) + num_groups - 1);
        return .{
            .unit = .kg_ops_mlx_steel_gemm_gather_nax,
            .use_nax = true,
            .bm = bm,
            .bn = bn,
            .bk = bk,
            .wm = wm,
            .wn = wn,
            .align_n = (n % bn) == 0,
            .align_k = (k % bk) == 0,
            .grid = .{ root.types.ceilDiv(n, bn), tiles_m, 1 },
            .group_dims = .{ 32, wn, wm },
            .kernel_name = KernelName.print("steel_gather_mm_rhs_nax_n{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
                tb, tn, tn, bm, bn, bk, wm, wn,
            }),
        };
    } else {
        const bm: u32 = 16;
        const bn: u32 = 64;
        const bk: u32 = 16;
        const wm: u32 = 1;
        const wn: u32 = 2;
        const tiles_m: u32 = @min(m_total, root.types.ceilDiv(m_total, bm) + num_groups - 1);
        return .{
            .unit = .kg_ops_mlx_steel_gemm_gather,
            .use_nax = false,
            .bm = bm,
            .bn = bn,
            .bk = bk,
            .wm = wm,
            .wn = wn,
            .align_n = (n % bn) == 0,
            .align_k = (k % bk) == 0,
            .grid = .{ root.types.ceilDiv(n, bn), tiles_m, 1 },
            .group_dims = .{ 32, wn, wm },
            .kernel_name = KernelName.print("steel_gather_mm_rhs_n{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
                tb, tn, tn, bm, bn, bk, wm, wn,
            }),
        };
    }
}

/// 1:1 port of `gather_mv` (`matmul.cpp:2550-2648`).
pub fn planGatherMv(
    dtype: FloatDType,
    out_vector_len: u32,
    in_vector_len: u32,
    batch_size_out: u32,
    is_mv: bool,
    mat_transposed: bool,
) GatherMvPlan {
    const transpose_mat = (!is_mv) != mat_transposed;
    var tm: u32 = 4;
    var tn: u32 = 4;
    var sm: u32 = 1;
    var sn: u32 = 32;
    var bm: u32 = 1;
    var bn: u32 = 1;
    var n_out_per_tgp: u32 = 1;

    if (transpose_mat) {
        if (in_vector_len >= 8192 and out_vector_len >= 2048) {
            sm = 4;
            sn = 8;
        } else {
            sm = 8;
            sn = 4;
        }
        if (out_vector_len >= 2048) {
            bn = 16;
        } else if (out_vector_len >= 512) {
            bn = 4;
        } else {
            bn = 2;
        }
        tn = if (out_vector_len < 4) 1 else 4;
        n_out_per_tgp = bn * sn * tn;
    } else {
        bm = if (out_vector_len >= 4096) 8 else 4;
        sn = 32;
        tm = if (out_vector_len < 4) 1 else 4;
        n_out_per_tgp = bm * sm * tm;
    }

    const dt_name = typeToName(dtype);
    const kname = if (transpose_mat)
        KernelName.print("gemv_t_gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{
            dt_name, bm, bn, sm, sn, tm, tn,
        })
    else
        KernelName.print("gemv_gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{
            dt_name, bm, bn, sm, sn, tm, tn,
        });

    return .{
        .is_mv = is_mv,
        .transpose_mat = transpose_mat,
        .in_vector_len = in_vector_len,
        .out_vector_len = out_vector_len,
        .bm = bm,
        .bn = bn,
        .sm = sm,
        .sn = sn,
        .tm = tm,
        .tn = tn,
        .grid = .{ root.types.ceilDiv(out_vector_len, n_out_per_tgp), 1, batch_size_out },
        .group_dims = .{ 32, bn, bm },
        .kernel_name = kname,
    };
}

/// 1:1 port of `gather_mm` (`matmul.cpp:2809-2946`).
pub fn planGatherMmSteel(
    dtype: FloatDType,
    m: u32,
    n: u32,
    k: u32,
    batch_ndim: u32,
    batch_size_out: u32,
    transpose_a: bool,
    transpose_b: bool,
    arch_size: u8,
) GatherMmSteelPlan {
    const tile = steelTileForDev(arch_size, dtype, transpose_a, transpose_b, m, n, k, batch_size_out);
    const ta: u8 = if (transpose_a) 't' else 'n';
    const tb: u8 = if (transpose_b) 't' else 'n';
    const tn = typeToName(dtype);
    return .{
        .bm = tile.bm,
        .bn = tile.bn,
        .bk = tile.bk,
        .wm = tile.wm,
        .wn = tile.wn,
        .has_batch = batch_ndim > 1,
        .align_m = (m % tile.bm) == 0,
        .align_n = (n % tile.bn) == 0,
        .align_k = (k % tile.bk) == 0,
        .grid = .{ root.types.ceilDiv(n, tile.bn), root.types.ceilDiv(m, tile.bm), batch_size_out },
        .group_dims = .{ 32, tile.wn, tile.wm },
        .kernel_name = KernelName.print("steel_gather_mm_{c}{c}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
            ta, tb, tn, tn, tile.bm, tile.bn, tile.bk, tile.wm, tile.wn,
        }),
    };
}

const OffsetsArg = enum { indices, offsets };
const OffsetsRoute = enum { offsets };
const OffsetsDims = struct { m: u32, e: u32 };

fn offsetsDims(_: *const op_contract.Facts(OffsetsArg), d: OffsetsDims) op_contract.Error!op_contract.Need(OffsetsArg, OffsetsDims) {
    if (d.m == 0 or d.e == 0) return error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .indices = d.m, .offsets = d.e }) };
}

pub const offsets_contract: op_contract.OpContract(OffsetsArg, OffsetsRoute, OffsetsDims, OffsetsDims) = .{
    .args = .init(.{
        .indices = contigArg(OffsetsRoute, .buffer_ro, true, op_contract.DTypeSet.only(.uint32)),
        .offsets = contigArg(OffsetsRoute, .buffer_wo, true, op_contract.DTypeSet.only(.int32)),
    }),
    .kernels = .init(.{ .offsets = &.{"gather_mm_offsets"} }),
    .dims = offsetsDims,
};

const GatherRhsArg = enum { a, b, offsets, out };
const GatherRhsRoute = enum { plain, nax };
const GatherRhsDims = struct { m: u32, n: u32, k: u32, e: u32, dtype: FloatDType };

fn gatherRhsDims(facts: *const op_contract.Facts(GatherRhsArg), d: GatherRhsDims) op_contract.Error!op_contract.Need(GatherRhsArg, GatherRhsDims) {
    if (d.m == 0 or d.n == 0 or d.k == 0 or d.e == 0) return error.InvalidShape;
    const expected = d.dtype.toDType();
    if (facts.get(.a).?.dtype != expected or facts.get(.b).?.dtype != expected or facts.get(.out).?.dtype != expected) {
        return error.InvalidDType;
    }
    return .{ .dims = d, .elems = .init(.{
        .a = 1,
        .b = 1,
        .offsets = d.e,
        .out = try op_contract.checkedMulU64(d.m, d.n),
    }) };
}

const GATHER_RHS_PLAIN_KERNELS: [6][:0]const u8 = .{
    "steel_gather_mm_rhs_nn_float16_float16_bm16_bn64_bk16_wm1_wn2",
    "steel_gather_mm_rhs_nt_float16_float16_bm16_bn64_bk16_wm1_wn2",
    "steel_gather_mm_rhs_nn_bfloat16_bfloat16_bm16_bn64_bk16_wm1_wn2",
    "steel_gather_mm_rhs_nt_bfloat16_bfloat16_bm16_bn64_bk16_wm1_wn2",
    "steel_gather_mm_rhs_nn_float32_float32_bm16_bn64_bk16_wm1_wn2",
    "steel_gather_mm_rhs_nt_float32_float32_bm16_bn64_bk16_wm1_wn2",
};

const GATHER_RHS_NAX_KERNELS: [18][:0]const u8 = blk: {
    @setEvalBranchQuota(200_000);
    var out: [18][:0]const u8 = undefined;
    const dts = [_][]const u8{ "float16", "bfloat16", "float32" };
    const bms = [_][2]u32{ .{ 16, 1 }, .{ 32, 1 }, .{ 64, 2 } };
    const trs = [_][]const u8{ "nn", "nt" };
    var i: usize = 0;
    for (dts) |dt| {
        for (bms) |bm| {
            for (trs) |tr| {
                out[i] = std.fmt.comptimePrint("steel_gather_mm_rhs_nax_{s}_{s}_{s}_bm{d}_bn128_bk128_wm{d}_wn4", .{
                    tr, dt, dt, bm[0], bm[1],
                });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

pub const gather_rhs_contract: op_contract.OpContract(GatherRhsArg, GatherRhsRoute, GatherRhsDims, GatherRhsDims) = .{
    .args = .init(.{
        .a = stridedArg(GatherRhsRoute, .buffer_ro, true, FLOAT_DTYPES),
        .b = stridedArg(GatherRhsRoute, .buffer_ro, true, FLOAT_DTYPES),
        .offsets = contigArg(GatherRhsRoute, .buffer_ro, true, op_contract.DTypeSet.only(.int32)),
        .out = contigArg(GatherRhsRoute, .buffer_wo, true, FLOAT_DTYPES),
    }),
    .kernels = .init(.{
        .plain = &GATHER_RHS_PLAIN_KERNELS,
        .nax = &GATHER_RHS_NAX_KERNELS,
    }),
    .dims = gatherRhsDims,
};

const GatherGenArg = enum { a, b, lhs_indices, rhs_indices, out };
const GatherGenRoute = enum { mv, wide, steel };
const GatherGenDims = struct { out_elems: u64, dtype: FloatDType };

fn gatherGenDims(facts: *const op_contract.Facts(GatherGenArg), d: GatherGenDims) op_contract.Error!op_contract.Need(GatherGenArg, GatherGenDims) {
    if (d.out_elems == 0) return error.InvalidShape;
    const expected = d.dtype.toDType();
    if (facts.get(.a).?.dtype != expected or facts.get(.b).?.dtype != expected or facts.get(.out).?.dtype != expected) {
        return error.InvalidDType;
    }
    return .{ .dims = d, .elems = .init(.{
        .a = 1,
        .b = 1,
        .lhs_indices = 1,
        .rhs_indices = 1,
        .out = d.out_elems,
    }) };
}

const GATHER_MV_KERNELS: [24][:0]const u8 = blk: {
    @setEvalBranchQuota(500_000);
    var out: [24][:0]const u8 = undefined;
    const dts = [_][]const u8{ "float32", "float16", "bfloat16" };
    const mv_b = [_][6]u32{
        .{ 4, 1, 1, 32, 1, 4 },
        .{ 4, 1, 1, 32, 4, 4 },
        .{ 8, 1, 1, 32, 4, 4 },
    };
    const mvt_b = [_][6]u32{
        .{ 1, 2, 8, 4, 4, 1 },
        .{ 1, 2, 8, 4, 4, 4 },
        .{ 1, 4, 8, 4, 4, 4 },
        .{ 1, 16, 8, 4, 4, 4 },
        .{ 1, 16, 4, 8, 4, 4 },
    };
    var i: usize = 0;
    for (dts) |dt| {
        for (mv_b) |b| {
            out[i] = std.fmt.comptimePrint("gemv_gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{
                dt, b[0], b[1], b[2], b[3], b[4], b[5],
            });
            i += 1;
        }
        for (mvt_b) |b| {
            out[i] = std.fmt.comptimePrint("gemv_t_gather_{s}_bm{d}_bn{d}_sm{d}_sn{d}_tm{d}_tn{d}", .{
                dt, b[0], b[1], b[2], b[3], b[4], b[5],
            });
            i += 1;
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const GATHER_WIDE_KERNELS: [24][:0]const u8 = blk: {
    @setEvalBranchQuota(500_000);
    var out: [24][:0]const u8 = undefined;
    const dts = [_][]const u8{ "float32", "float16", "bfloat16" };
    var i: usize = 0;
    for (dts) |dt| {
        for (2..6) |nv| {
            for ([_]u32{ 16, 32 }) |kl| {
                out[i] = std.fmt.comptimePrint("gemv_wide_gather_{s}_nv{d}_kl{d}", .{ dt, nv, kl });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

const GATHER_STEEL_KERNELS: [60][:0]const u8 = blk: {
    @setEvalBranchQuota(500_000);
    var out: [60][:0]const u8 = undefined;
    const dts = [_][]const u8{ "float16", "bfloat16", "float32" };
    const trs = [_][]const u8{ "nn", "nt", "tn", "tt" };
    const tiles = [_][5]u32{
        .{ 64, 64, 16, 2, 2 },
        .{ 64, 64, 16, 1, 2 },
        .{ 64, 32, 32, 2, 2 },
        .{ 32, 64, 16, 1, 2 },
        .{ 32, 32, 16, 2, 2 },
    };
    var i: usize = 0;
    for (dts) |dt| {
        for (tiles) |t| {
            for (trs) |tr| {
                out[i] = std.fmt.comptimePrint("steel_gather_mm_{s}_{s}_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{
                    tr, dt, dt, t[0], t[1], t[2], t[3], t[4],
                });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

pub const gather_gen_contract: op_contract.OpContract(GatherGenArg, GatherGenRoute, GatherGenDims, GatherGenDims) = .{
    .args = .init(.{
        .a = stridedArg(GatherGenRoute, .buffer_ro, true, FLOAT_DTYPES),
        .b = stridedArg(GatherGenRoute, .buffer_ro, true, FLOAT_DTYPES),
        .lhs_indices = stridedArg(GatherGenRoute, .buffer_ro, true, op_contract.DTypeSet.only(.uint32)),
        .rhs_indices = stridedArg(GatherGenRoute, .buffer_ro, true, op_contract.DTypeSet.only(.uint32)),
        .out = contigArg(GatherGenRoute, .buffer_wo, true, FLOAT_DTYPES),
    }),
    .kernels = .init(.{
        .mv = &GATHER_MV_KERNELS,
        .wide = &GATHER_WIDE_KERNELS,
        .steel = &GATHER_STEEL_KERNELS,
    }),
    .dims = gatherGenDims,
};

/// `gather_mm_offsets` (`matmul.cpp:2335-2357`): the first row of each of the `e` groups in the `m`
/// sorted, row-contiguous indices, then a barrier. Leaves its own pipeline bound.
pub fn encodeGatherMmOffsets(ctx: *root.Context, enc: *ext.Encoder, indices_u32: ext.Tensor, offsets_i32: ext.Tensor, m: u32, e: u32) ext.Error!void {
    const facts: op_contract.Facts(OffsetsArg) = .init(.{ .indices = indices_u32.facts(), .offsets = offsets_i32.facts() });
    const v = try op_contract.validate(&offsets_contract, .offsets, &facts, .{ .m = m, .e = e });
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, metal_units.get(.kg_ops_mlx_gather_mm_offsets).source, "gather_mm_offsets", .mlx_stock, &.none);
    const m_i32: i32 = @intCast(m);
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(indices_u32, 0);
    try enc.setTensor(offsets_i32, 1);
    try enc.setValue(i32, &m_i32, 2);
    try enc.launchThreads(v.ticket(), .{ e, 1, 1 }, .{ @min(e, pso.max_tg_threads), 1, 1 });
    enc.memoryBarrierBuffers();
}

pub fn encodeGatherMmRhs(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: GatherMmRhsPlan,
    dtype: FloatDType,
    a: ext.Tensor,
    b: ext.Tensor,
    rhs_indices_u32: ext.Tensor,
    offsets_i32: ext.Tensor,
    out: ext.Tensor,
    m_total: u32,
    n: u32,
    k: u32,
    ldb: i32,
    batch_stride_b: i64,
    num_groups: u32,
) ext.Error!void {
    const rhs_facts: op_contract.Facts(GatherRhsArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .offsets = offsets_i32.facts(),
        .out = out.facts(),
    });
    const rhs_v = try op_contract.validate(&gather_rhs_contract, if (plan.use_nax) .nax else .plain, &rhs_facts, .{
        .m = m_total,
        .n = n,
        .k = k,
        .e = num_groups,
        .dtype = dtype,
    });

    const fc = plan.fnConstants();
    const rhs_pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(plan.unit).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
        &fc,
    );

    // Pass 1: gather_mm_offsets
    try encodeGatherMmOffsets(ctx, enc, rhs_indices_u32, offsets_i32, m_total, num_groups);

    // Pass 2: steel_gather_mm_rhs{,_nax}
    const tiles_m: u32 = @min(m_total, root.types.ceilDiv(m_total, plan.bm) + num_groups - 1);
    const params: GemmParams = .{
        .M = @intCast(m_total),
        .N = @intCast(n),
        .K = @intCast(k),
        .lda = @intCast(k),
        .ldb = ldb,
        .ldd = @intCast(n),
        .tiles_n = @intCast(root.types.ceilDiv(n, plan.bn)),
        .tiles_m = @intCast(tiles_m),
        .batch_stride_a = 0,
        .batch_stride_b = batch_stride_b,
        .batch_stride_d = 0,
        .swizzle_log = 0,
        .gemm_k_iterations_aligned = @intCast(k / plan.bk),
        .batch_ndim = 0,
    };
    const e_i32: i32 = @intCast(num_groups);
    try enc.bindSpecializedPipeline(rhs_v.ticket(), rhs_pso, &fc);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensorReadOnly(offsets_i32, 2);
    try enc.setTensor(out, 3);
    try enc.setValue(GemmParams, &params, 4);
    try enc.setValue(i32, &e_i32, 5);
    try enc.launchThreadgroups(rhs_v.ticket(), plan.grid, plan.group_dims);
}

pub const GatherBatchMeta = struct {
    batch_ndim: u32,
    out_shape: [MAX_DIMS]i32,
    out_ndim: u32,
    lhs_idx_strides: [MAX_DIMS]i64,
    rhs_idx_strides: [MAX_DIMS]i64,
    a_ndim: u32,
    a_shape: [MAX_DIMS]i32,
    a_strides: [MAX_DIMS]i64,
    b_ndim: u32,
    b_shape: [MAX_DIMS]i32,
    b_strides: [MAX_DIMS]i64,
};

pub fn encodeGatherMv(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: GatherMvPlan,
    dtype: FloatDType,
    a: ext.Tensor,
    b: ext.Tensor,
    lhs_indices_u32: ext.Tensor,
    rhs_indices_u32: ext.Tensor,
    out: ext.Tensor,
    mat_ld: i32,
    out_elems: u64,
    meta: GatherBatchMeta,
) ext.Error!void {
    const facts: op_contract.Facts(GatherGenArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .lhs_indices = lhs_indices_u32.facts(),
        .rhs_indices = rhs_indices_u32.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&gather_gen_contract, .mv, &facts, .{
        .out_elems = out_elems,
        .dtype = dtype,
    });
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_all_gemv).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(v.ticket(), pso);

    // is_mv == false (M==1): mat = b, vec = a, mat_indices = rhs, vec_indices = lhs.
    // is_mv == true  (N==1): mat = a, vec = b, mat_indices = lhs, vec_indices = rhs.
    const mat_t = if (plan.is_mv) a else b;
    const vec_t = if (plan.is_mv) b else a;
    const mat_idx_t = if (plan.is_mv) lhs_indices_u32 else rhs_indices_u32;
    const vec_idx_t = if (plan.is_mv) rhs_indices_u32 else lhs_indices_u32;
    const vec_ndim: u32 = if (plan.is_mv) meta.b_ndim else meta.a_ndim;
    const vec_shape = if (plan.is_mv) meta.b_shape else meta.a_shape;
    const vec_strides = if (plan.is_mv) meta.b_strides else meta.a_strides;
    const mat_ndim: u32 = if (plan.is_mv) meta.a_ndim else meta.b_ndim;
    const mat_shape = if (plan.is_mv) meta.a_shape else meta.b_shape;
    const mat_strides = if (plan.is_mv) meta.a_strides else meta.b_strides;
    const vec_idx_str = if (plan.is_mv) meta.rhs_idx_strides else meta.lhs_idx_strides;
    const mat_idx_str = if (plan.is_mv) meta.lhs_idx_strides else meta.rhs_idx_strides;

    const bn: usize = @intCast(meta.batch_ndim);
    var idx_strides: [2 * MAX_DIMS]i64 = @splat(0);
    const idx_str_len: usize = if (bn > 0) 2 * bn else 2;
    if (bn > 0) {
        @memcpy(idx_strides[0..bn], vec_idx_str[0..bn]);
        @memcpy(idx_strides[bn .. 2 * bn], mat_idx_str[0..bn]);
    }

    const in_len: i32 = @intCast(plan.in_vector_len);
    const out_len: i32 = @intCast(plan.out_vector_len);
    const bnd: i32 = @intCast(meta.batch_ndim);
    const bnd_vec: i32 = @intCast(vec_ndim -| 2);
    const bnd_mat: i32 = @intCast(mat_ndim -| 2);

    try enc.setTensorReadOnly(mat_t, 0);
    try enc.setTensorReadOnly(vec_t, 1);
    try enc.setTensor(out, 3);
    try enc.setValue(i32, &in_len, 4);
    try enc.setValue(i32, &out_len, 5);
    try enc.setValue(i32, &mat_ld, 6);
    try enc.setValue(i32, &bnd, 9);
    try setSliceBytes(enc, meta.out_shape[0..meta.out_ndim], 10);
    try setSliceBytes(enc, idx_strides[0..idx_str_len], 11);
    try enc.setValue(i32, &bnd_vec, 12);
    try setSliceBytes(enc, vec_shape[0..vec_ndim], 13);
    try setSliceBytes(enc, vec_strides[0..vec_ndim], 14);
    try enc.setValue(i32, &bnd_mat, 15);
    try setSliceBytes(enc, mat_shape[0..mat_ndim], 16);
    try setSliceBytes(enc, mat_strides[0..mat_ndim], 17);
    try enc.setTensorReadOnly(vec_idx_t, 18);
    try enc.setTensorReadOnly(mat_idx_t, 19);
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.group_dims);
}

pub fn encodeGatherMmSteel(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: GatherMmSteelPlan,
    dtype: FloatDType,
    a: ext.Tensor,
    b: ext.Tensor,
    lhs_indices_u32: ext.Tensor,
    rhs_indices_u32: ext.Tensor,
    out: ext.Tensor,
    m: u32,
    n: u32,
    k: u32,
    lda: i32,
    ldb: i32,
    out_elems: u64,
    meta: GatherBatchMeta,
) ext.Error!void {
    const facts: op_contract.Facts(GatherGenArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .lhs_indices = lhs_indices_u32.facts(),
        .rhs_indices = rhs_indices_u32.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&gather_gen_contract, .steel, &facts, .{
        .out_elems = out_elems,
        .dtype = dtype,
    });
    const fc = plan.fnConstants();
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_steel_gemm_gather).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
        &fc,
    );
    const params: GemmParams = .{
        .M = @intCast(m),
        .N = @intCast(n),
        .K = @intCast(k),
        .lda = lda,
        .ldb = ldb,
        .ldd = @intCast(n),
        .tiles_n = @intCast(root.types.ceilDiv(n, plan.bn)),
        .tiles_m = @intCast(root.types.ceilDiv(m, plan.bm)),
        .batch_stride_a = if (meta.batch_ndim > 0) meta.lhs_idx_strides[0] else 0,
        .batch_stride_b = if (meta.batch_ndim > 0) meta.rhs_idx_strides[0] else 0,
        .batch_stride_d = @as(i64, m) * @as(i64, n),
        .swizzle_log = 0,
        .gemm_k_iterations_aligned = @intCast(k / plan.bk),
        .batch_ndim = @intCast(meta.batch_ndim),
    };
    const bn: usize = @max(@as(usize, 1), @as(usize, @intCast(meta.batch_ndim)));
    const bnd_a: i32 = @intCast(meta.a_ndim -| 2);
    const bnd_b: i32 = @intCast(meta.b_ndim -| 2);

    try enc.bindSpecializedPipeline(v.ticket(), pso, &fc);
    try enc.setTensorReadOnly(a, 0);
    try enc.setTensorReadOnly(b, 1);
    try enc.setTensorReadOnly(lhs_indices_u32, 2);
    try enc.setTensorReadOnly(rhs_indices_u32, 3);
    try enc.setTensor(out, 4);
    try enc.setValue(GemmParams, &params, 5);
    try setSliceBytes(enc, meta.out_shape[0..bn], 6);
    try setSliceBytes(enc, meta.lhs_idx_strides[0..bn], 7);
    try setSliceBytes(enc, meta.rhs_idx_strides[0..bn], 8);
    try enc.setValue(i32, &bnd_a, 9);
    try setSliceBytes(enc, meta.a_shape[0..meta.a_ndim], 10);
    try setSliceBytes(enc, meta.a_strides[0..meta.a_ndim], 11);
    try enc.setValue(i32, &bnd_b, 12);
    try setSliceBytes(enc, meta.b_shape[0..meta.b_ndim], 13);
    try setSliceBytes(enc, meta.b_strides[0..meta.b_ndim], 14);
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.group_dims);
}

pub fn encodeGatherMmWide(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: GatherMmWidePlan,
    dtype: FloatDType,
    a: ext.Tensor,
    b: ext.Tensor,
    lhs_indices_u32: ext.Tensor,
    rhs_indices_u32: ext.Tensor,
    out: ext.Tensor,
    m: u32,
    n: u32,
    k: u32,
    lda: i32,
    ldb: i32,
    out_elems: u64,
    meta: GatherBatchMeta,
) ext.Error!void {
    const facts: op_contract.Facts(GatherGenArg) = .init(.{
        .a = a.facts(),
        .b = b.facts(),
        .lhs_indices = lhs_indices_u32.facts(),
        .rhs_indices = rhs_indices_u32.facts(),
        .out = out.facts(),
    });
    const v = try op_contract.validate(&gather_gen_contract, .wide, &facts, .{
        .out_elems = out_elems,
        .dtype = dtype,
    });
    const fc = plan.fnConstants();
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_all_gemv).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
        &fc,
    );
    const bn: usize = @intCast(meta.batch_ndim);
    var idx_strides: [2 * MAX_DIMS]i64 = @splat(0);
    const idx_str_len: usize = if (bn > 0) 2 * bn else 2;
    if (bn > 0) {
        @memcpy(idx_strides[0..bn], meta.lhs_idx_strides[0..bn]);
        @memcpy(idx_strides[bn .. 2 * bn], meta.rhs_idx_strides[0..bn]);
    }
    const k_i32: i32 = @intCast(k);
    const n_i32: i32 = @intCast(n);
    const m_i32: i32 = @intCast(m);
    const bnd: i32 = @intCast(meta.batch_ndim);
    const bnd_a: i32 = @intCast(meta.a_ndim -| 2);
    const bnd_b: i32 = @intCast(meta.b_ndim -| 2);

    try enc.bindSpecializedPipeline(v.ticket(), pso, &fc);
    try enc.setTensorReadOnly(b, 0);
    try enc.setTensorReadOnly(a, 1);
    try enc.setTensor(out, 3);
    try enc.setValue(i32, &k_i32, 4);
    try enc.setValue(i32, &n_i32, 5);
    try enc.setValue(i32, &m_i32, 6);
    try enc.setValue(i32, &ldb, 7);
    try enc.setValue(i32, &lda, 8);
    try enc.setValue(i32, &bnd, 11);
    try setSliceBytes(enc, meta.out_shape[0..meta.out_ndim], 12);
    try setSliceBytes(enc, idx_strides[0..idx_str_len], 13);
    try enc.setValue(i32, &bnd_a, 14);
    try setSliceBytes(enc, meta.a_shape[0..meta.a_ndim], 15);
    try setSliceBytes(enc, meta.a_strides[0..meta.a_ndim], 16);
    try enc.setValue(i32, &bnd_b, 17);
    try setSliceBytes(enc, meta.b_shape[0..meta.b_ndim], 18);
    try setSliceBytes(enc, meta.b_strides[0..meta.b_ndim], 19);
    try enc.setTensorReadOnly(lhs_indices_u32, 20);
    try enc.setTensorReadOnly(rhs_indices_u32, 21);
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.group_dims);
}

fn setSliceBytes(enc: *ext.Encoder, slice: anytype, index: u32) ext.Error!void {
    const bytes = std.mem.sliceAsBytes(slice);
    return enc.setBytes(bytes.ptr, bytes.len, index);
}
