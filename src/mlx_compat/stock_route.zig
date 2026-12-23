// SPDX-License-Identifier: Apache-2.0
//! Single route owner for stock MLX 0.33.0 matmul-family kernel selection (`#579` route-class).
//!
//! Slice 3 (sorted bf16 affine `gather_qmm`): line-by-line transliteration of stock MLX v0.33.0's
//! `ops.cpp:5962-5963` (`right_sorted`) and `backend/metal/quantized.cpp:2754, 2273-2395, 2117-2254`
//! (`GatherQMM::eval_gpu` -> `gather_qmm_rhs` -> `gather_qmm_rhs_nax` on NAX GPUs, or
//! `affine_gather_qmm_rhs` on non-NAX GPUs), keyed on `(mode, dtype, bits)`.
//! `mlx_gather_qmm` calls `routeGatherQmm` + `encodeGatherQmmRhs`; nothing else selects or encodes
//! the sorted grouped gather_qmm kernel.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");

pub const QuantMode = enum {
    affine,
};

pub const FloatDType = enum {
    float16,
    bfloat16,
    float32,

    pub fn fromDType(dt: ext.DType) ?FloatDType {
        return switch (dt) {
            .float16 => .float16,
            .bfloat16 => .bfloat16,
            .float32 => .float32,
            else => null,
        };
    }

    /// `get_type_string` (mlx/backend/metal/utils.h).
    pub fn typeString(self: FloatDType) []const u8 {
        return switch (self) {
            .float16 => "float16_t",
            .bfloat16 => "bfloat16_t",
            .float32 => "float",
        };
    }
};

/// Implementation-table key for quantized gather matmul routes: `(mode, dtype, bits)`.
pub const GatherQmmKey = struct {
    mode: QuantMode,
    dtype: FloatDType,
    bits: i32,
};

pub const GatherQmmCall = struct {
    mode: QuantMode,
    dtype: FloatDType,
    bits: i32,
    group_size: i32,
    transpose: bool,
    /// Matrix rows per batch entry (`x.shape[-2]`, `quantized.cpp:2743`).
    m: i32,
    /// Total batch entries (`out.size / M / N`, `quantized.cpp:2745`).
    b: i32,
    /// Expert count (`w.size / w.shape[-1] / w.shape[-2]`, `quantized.cpp:2746`).
    e: i32,
    /// Output columns (`out.shape[-1]`, `quantized.cpp:2744`).
    n: i32,
    /// Reduction dim (`x.shape[-1]`, `quantized.cpp:2742`).
    k: i32,
    sorted_indices: bool,
    has_lhs_indices: bool,
    has_rhs_indices: bool,
    supports_nax: bool,
    enable_tf32: bool = false,
};

pub const KernelName = struct {
    buf: [96]u8 = undefined,
    len: usize = 0,

    pub fn slice(self: *const KernelName) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn sliceZ(self: *const KernelName) [:0]const u8 {
        return self.buf[0..self.len :0];
    }

    fn print(comptime fmt: []const u8, args: anytype) KernelName {
        var k: KernelName = .{};
        const s = std.fmt.bufPrint(k.buf[0 .. k.buf.len - 1], fmt, args) catch unreachable;
        k.len = s.len;
        k.buf[k.len] = 0;
        return k;
    }
};

pub const RhsPlan = struct {
    unit: metal_units.UnitId,
    offsets_unit: metal_units.UnitId,
    math_mode: root.MathMode,
    use_nax: bool,
    bm: i32,
    bn: i32,
    bk: i32,
    wm: i32,
    wn: i32,
    align_n: bool,
    align_k: bool,
    kernel_name: KernelName,

    /// Function constants declared by `affine_gather_qmm_rhs{,_nax}` (`quantized.cpp:2195-2198, 2348-2351`):
    /// `align_N` at index 201 and `align_K` at index 202.
    pub fn fnConstants(self: RhsPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        fc.putBool(201, self.align_n) catch unreachable;
        fc.putBool(202, self.align_k) catch unreachable;
        return fc;
    }

    /// `grid_dims.x = ceil(N / bn)` (`quantized.cpp:2235, 2394`).
    pub fn tilesN(self: RhsPlan, n: i32) u32 {
        return @intCast(@divTrunc(n + self.bn - 1, self.bn));
    }

    /// `grid_dims.y = min(M, ceil(M / bm) + E - 1)` (`quantized.cpp:2235, 2394`).
    pub fn tilesM(self: RhsPlan, m_rows: i32, e: i32) u32 {
        const by_tile = @divTrunc(m_rows + self.bm - 1, self.bm) + e - 1;
        return @intCast(@min(m_rows, by_tile));
    }
};

pub const GatherQmmRoute = union(enum) {
    /// Stock `gather_qmm_rhs`: `affine_gather_qmm_rhs_nax` on NAX GPUs (`use_nax == true`) or
    /// `affine_gather_qmm_rhs` on non-NAX GPUs (`use_nax == false`).
    rhs: RhsPlan,
    /// Unsorted, below `B >= 16` / `B/E >= 4`, `M != 1`, non-bf16, or non-transposed
    /// routes stay on the existing path in this slice.
    legacy_fallback,
};

/// Implementation-table lookup keyed on `(mode, dtype, bits)` for sorted `gather_qmm_rhs{,_nax}`.
/// Returns true iff the vendored stock MLX 0.33.0 units (`packages/groups/gather/`) instantiate
/// this `(mode, dtype, bits, group_size, transpose)` specialization.
fn tableHasSortedRhs(key: GatherQmmKey, group_size: i32, transpose: bool) bool {
    if (!transpose) return false;
    if (group_size != 32 and group_size != 64 and group_size != 128) return false;
    return switch (key.mode) {
        .affine => switch (key.dtype) {
            .bfloat16 => switch (key.bits) {
                2, 3, 4, 5, 6, 8 => true,
                else => false,
            },
            .float16, .float32 => false,
        },
    };
}

/// Stock MLX 0.33.0 route selection for sorted `gather_qmm`:
/// - `ops.cpp:5963`: `right_sorted = sorted_indices && !lhs_indices` (deliberate fallback in this
///   slice when `rhs_indices` is absent; stock fills an arange over `w`'s batch).
///   Like stock MLX, setting `sorted_indices = true` trusts the caller's flag (`gather_mm_offsets`
///   runs binary search over `rhs_indices`), so unsorted, negative, or out-of-range `rhs_indices`
///   follow stock MLX's behavior rather than the legacy fallback's wrap/clamp.
/// - `quantized.cpp:2754`: `M == 1 && B >= 16 && right_sorted && B / E >= 4` -> `gather_qmm_rhs`.
/// - `quantized.cpp:2273-2274`: `is_nax_available() && (enable_tf32 || x.dtype != float32)` ->
///   `gather_qmm_rhs_nax` (`bm = (M / E < 64) ? 32 : 64`, `bn = 64`, `bk = 64`, `wm = 2`, `wn = 2`),
///   else `gather_qmm_rhs` (`bm = 16`, `bn = 32`, `bk = 32`, `wm = 1`, `wn = 2`).
/// - Both paths bind `align_N = (N % bn) == 0` (fc 201) and `align_K = (K % bk) == 0` (fc 202).
pub fn routeGatherQmm(call: GatherQmmCall) GatherQmmRoute {
    // ops.cpp:5963: stock checks `sorted_indices && !lhs_indices_`; requiring `has_rhs_indices` is
    // a deliberate fallback so omitted-rhs_indices calls stay on legacy_fallback in this slice.
    const right_sorted = call.sorted_indices and !call.has_lhs_indices and call.has_rhs_indices;
    // quantized.cpp:2754: if (M == 1 && B >= 16 && right_sorted_ == true && B / E >= 4)
    if (call.m != 1 or call.b < 16 or !right_sorted or call.e <= 0 or @divTrunc(call.b, call.e) < 4) {
        return .legacy_fallback;
    }
    const key: GatherQmmKey = .{
        .mode = call.mode,
        .dtype = call.dtype,
        .bits = call.bits,
    };
    if (!tableHasSortedRhs(key, call.group_size, call.transpose)) {
        return .legacy_fallback;
    }

    // quantized.cpp:2273-2274: NAX vs non-NAX dispatch inside gather_qmm_rhs
    const use_nax = call.supports_nax and (call.enable_tf32 or call.dtype != .float32);
    if (use_nax) {
        // quantized.cpp:2169-2198
        const bm: i32 = if (@divTrunc(call.b, call.e) < 64) 32 else 64;
        const bn: i32 = 64;
        const bk: i32 = 64;
        const wm: i32 = 2;
        const wn: i32 = 2;
        const align_n = @rem(call.n, bn) == 0;
        const align_k = @rem(call.k, bk) == 0;
        const name = KernelName.print("affine_gather_qmm_rhs_nax_{s}_gs_{d}_b_{d}_hgs_0_t_{d}_bm_{d}_bn_{d}", .{
            call.dtype.typeString(),
            call.group_size,
            call.bits,
            @intFromBool(call.transpose),
            bm,
            bn,
        });
        return .{ .rhs = .{
            .unit = .kg_gather_quantized_nax,
            .offsets_unit = .kg_gather_offsets,
            .math_mode = .mlx_safe,
            .use_nax = true,
            .bm = bm,
            .bn = bn,
            .bk = bk,
            .wm = wm,
            .wn = wn,
            .align_n = align_n,
            .align_k = align_k,
            .kernel_name = name,
        } };
    }

    // quantized.cpp:2324-2351: non-NAX affine_gather_qmm_rhs
    const bm: i32 = 16;
    const bn: i32 = 32;
    const bk: i32 = 32;
    const wm: i32 = 1;
    const wn: i32 = 2;
    const align_n = @rem(call.n, bn) == 0;
    const align_k = @rem(call.k, bk) == 0;
    const name = KernelName.print("affine_gather_qmm_rhs_{s}_gs_{d}_b_{d}_hgs_0_t_{d}", .{
        call.dtype.typeString(),
        call.group_size,
        call.bits,
        @intFromBool(call.transpose),
    });
    return .{ .rhs = .{
        .unit = .kg_gather_quantized,
        .offsets_unit = .kg_gather_offsets,
        .math_mode = .mlx_safe,
        .use_nax = false,
        .bm = bm,
        .bn = bn,
        .bk = bk,
        .wm = wm,
        .wn = wn,
        .align_n = align_n,
        .align_k = align_k,
        .kernel_name = name,
    } };
}

const GatherOffsetsArg = enum { rhs_indices, offsets };
const GatherOffsetsRoute = enum { offsets };
const GatherOffsetsDims = struct { m_rows: u32, e: u32 };

fn gatherOffsetsDims(
    facts: *const op_contract.Facts(GatherOffsetsArg),
    extra: GatherOffsetsDims,
) op_contract.Error!op_contract.Need(GatherOffsetsArg, GatherOffsetsDims) {
    _ = facts;
    if (extra.m_rows == 0 or extra.e == 0) return error.InvalidShape;
    return .{
        .dims = extra,
        .elems = .init(.{
            .rhs_indices = extra.m_rows,
            .offsets = extra.e,
        }),
    };
}

const gather_offsets_contract: op_contract.OpContract(
    GatherOffsetsArg,
    GatherOffsetsRoute,
    GatherOffsetsDims,
    GatherOffsetsDims,
) = .{
    .args = .init(.{
        .rhs_indices = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .offsets = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .offsets = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .offsets = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{ .offsets = &.{"gather_mm_offsets"} }),
    .dims = gatherOffsetsDims,
};

const GatherRhsArg = enum { x, w, scales, biases, offsets, y_out };
const GatherRhsRoute = enum { rhs_nax_bf16, rhs_bf16 };
const GatherRhsDims = struct { m_rows: u32, n: u32, k: u32, e: u32 };

const RHS_NAX_BF16_KERNELS: [36][:0]const u8 = blk: {
    const group_sizes = [_]i32{ 32, 64, 128 };
    const bits_list = [_]i32{ 2, 3, 4, 5, 6, 8 };
    const bms = [_]i32{ 32, 64 };
    var out: [36][:0]const u8 = undefined;
    var i: usize = 0;
    for (group_sizes) |gs| {
        for (bits_list) |b| {
            for (bms) |bm| {
                out[i] = std.fmt.comptimePrint(
                    "affine_gather_qmm_rhs_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_t_1_bm_{d}_bn_64",
                    .{ gs, b, bm },
                );
                i += 1;
            }
        }
    }
    break :blk out;
};

const RHS_BF16_KERNELS: [18][:0]const u8 = blk: {
    const group_sizes = [_]i32{ 32, 64, 128 };
    const bits_list = [_]i32{ 2, 3, 4, 5, 6, 8 };
    var out: [18][:0]const u8 = undefined;
    var i: usize = 0;
    for (group_sizes) |gs| {
        for (bits_list) |b| {
            out[i] = std.fmt.comptimePrint(
                "affine_gather_qmm_rhs_bfloat16_t_gs_{d}_b_{d}_hgs_0_t_1",
                .{ gs, b },
            );
            i += 1;
        }
    }
    break :blk out;
};

fn gatherRhsDims(
    facts: *const op_contract.Facts(GatherRhsArg),
    extra: GatherRhsDims,
) op_contract.Error!op_contract.Need(GatherRhsArg, GatherRhsDims) {
    if (extra.m_rows == 0 or extra.n == 0 or extra.k == 0 or extra.e == 0) return error.InvalidShape;
    return .{
        .dims = extra,
        .elems = .init(.{
            .x = try op_contract.checkedElemCount(facts.get(.x).?),
            .w = try op_contract.checkedElemCount(facts.get(.w).?),
            .scales = try op_contract.checkedElemCount(facts.get(.scales).?),
            .biases = try op_contract.checkedElemCount(facts.get(.biases).?),
            .offsets = extra.e,
            .y_out = try op_contract.checkedMulU64(extra.m_rows, extra.n),
        }),
    };
}

const gather_rhs_contract: op_contract.OpContract(
    GatherRhsArg,
    GatherRhsRoute,
    GatherRhsDims,
    GatherRhsDims,
) = .{
    .args = .init(.{
        .x = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .rhs_nax_bf16 = .row_contiguous, .rhs_bf16 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .w = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .rhs_nax_bf16 = .row_contiguous, .rhs_bf16 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .scales = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .rhs_nax_bf16 = .row_contiguous, .rhs_bf16 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .biases = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .rhs_nax_bf16 = .row_contiguous, .rhs_bf16 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .offsets = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.int32),
            .dtype_as = null,
            .layout = .init(.{ .rhs_nax_bf16 = .row_contiguous, .rhs_bf16 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .y_out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .rhs_nax_bf16 = .row_contiguous, .rhs_bf16 = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{
        .rhs_nax_bf16 = &RHS_NAX_BF16_KERNELS,
        .rhs_bf16 = &RHS_BF16_KERNELS,
    }),
    .dims = gatherRhsDims,
};

/// Encodes `gather_mm_offsets` (`matmul.cpp:2335-2355`) followed by `affine_gather_qmm_rhs_nax`
/// (NAX, `quantized.cpp:2211-2253`) or `affine_gather_qmm_rhs` (non-NAX, `quantized.cpp:2371-2413`)
/// compiled through the `#928` function-constant specialization slot.
pub fn encodeGatherQmmRhs(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: RhsPlan,
    x: ext.Tensor,
    w: ext.Tensor,
    scales: ext.Tensor,
    biases: ext.Tensor,
    rhs_indices_u32: ext.Tensor,
    offsets_i32: ext.Tensor,
    y_out: ext.Tensor,
    m_rows: i32,
    n: i32,
    k: i32,
    e: i32,
) ext.Error!void {
    if (m_rows <= 0 or n <= 0 or k <= 0 or e <= 0) return error.InvalidShape;

    // Validate both op contracts and compile both pipelines before encoding pass 1 so a pass-2
    // validation or compile error returns cleanly without leaving pass 1 encoded.
    const off_facts: op_contract.Facts(GatherOffsetsArg) = .init(.{
        .rhs_indices = rhs_indices_u32.facts(),
        .offsets = offsets_i32.facts(),
    });
    const off_v = try op_contract.validate(&gather_offsets_contract, .offsets, &off_facts, .{
        .m_rows = @intCast(m_rows),
        .e = @intCast(e),
    });
    const rhs_route: GatherRhsRoute = if (plan.use_nax) .rhs_nax_bf16 else .rhs_bf16;
    const rhs_facts: op_contract.Facts(GatherRhsArg) = .init(.{
        .x = x.facts(),
        .w = w.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .offsets = offsets_i32.facts(),
        .y_out = y_out.facts(),
    });
    const rhs_v = try op_contract.validate(&gather_rhs_contract, rhs_route, &rhs_facts, .{
        .m_rows = @intCast(m_rows),
        .n = @intCast(n),
        .k = @intCast(k),
        .e = @intCast(e),
    });
    const offsets_pso = try ctx.pipelines.getOrCompileStaticFc(
        ctx.dev,
        .msl,
        metal_units.get(plan.offsets_unit).source,
        "gather_mm_offsets",
        plan.math_mode,
        &.none,
    );
    const fc = plan.fnConstants();
    const rhs_pso = try ctx.pipelines.getOrCompileStaticFc(
        ctx.dev,
        .msl,
        metal_units.get(plan.unit).source,
        plan.kernel_name.sliceZ(),
        plan.math_mode,
        &fc,
    );

    // Pass 1: gather_mm_offsets (matmul.cpp:2335-2355)
    const off_ticket = off_v.ticket();
    try enc.bindPipeline(off_ticket, offsets_pso);
    try enc.setTensorReadOnly(rhs_indices_u32, 0);
    try enc.setTensor(offsets_i32, 1);
    try enc.setValue(i32, &m_rows, 2);
    const g: u32 = @intCast(e);
    try enc.launchThreads(off_ticket, .{ g, 1, 1 }, .{ @min(g, offsets_pso.max_tg_threads), 1, 1 });

    enc.memoryBarrierBuffers();

    // Pass 2: affine_gather_qmm_rhs_nax (NAX) or affine_gather_qmm_rhs (non-NAX)
    const rhs_ticket = rhs_v.ticket();
    try enc.bindPipeline(rhs_ticket, rhs_pso);
    try enc.setTensorReadOnly(x, 0);
    try enc.setTensorReadOnly(w, 1);
    try enc.setTensorReadOnly(scales, 2);
    try enc.setTensorReadOnly(biases, 3);
    try enc.setTensorReadOnly(offsets_i32, 4);
    try enc.setTensor(y_out, 5);
    try enc.setValue(i32, &m_rows, 6);
    try enc.setValue(i32, &n, 7);
    try enc.setValue(i32, &k, 8);
    try enc.setValue(i32, &e, 9);
    try enc.launchThreadgroups(
        rhs_ticket,
        .{ plan.tilesN(n), plan.tilesM(m_rows, e), 1 },
        .{ 32, @intCast(plan.wn), @intCast(plan.wm) },
    );
}
