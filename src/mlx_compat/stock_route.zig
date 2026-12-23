// SPDX-License-Identifier: Apache-2.0
//! Single route owner for stock MLX 0.33.0 matmul-family kernel selection (`#579` route-class).
//!
//! Slice 3 (sorted bf16 affine `gather_qmm`): line-by-line transliteration of stock MLX v0.33.0's
//! `ops.cpp:5962-5963` (`right_sorted`) and `backend/metal/quantized.cpp:2754, 2273-2395, 2117-2254`
//! (`GatherQMM::eval_gpu` -> `gather_qmm_rhs` -> `gather_qmm_rhs_nax` on NAX GPUs, or
//! `affine_gather_qmm_rhs` on non-NAX GPUs), keyed on `(mode, dtype, bits)`.
//! `mlx_gather_qmm` calls `routeGatherQmm` + `encodeGatherQmmRhs`; nothing else selects or encodes
//! the sorted grouped gather_qmm kernel.
//!
//! bf16 affine 8-bit `quantized_matmul`: `routeQmm` + `encodeQmm` transliterate `dispatch_qmm_t`,
//! `qmm_splitk`, `qmm`, `qmm_nax` and `qmm_splitk_nax` (`quantized.cpp:2470-2577, 1714-1772, 1399-1436,
//! 1027-1120, 1557-1712`) for the NAX kernels. The row limit and the NAX split-K rules come from
//! `mlx_nax_qmm.zig`, which owns the 4-bit and 2-bit group-64 routes.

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

pub const QmmCall = struct {
    mode: QuantMode,
    dtype: FloatDType,
    bits: u32,
    group_size: u32,
    transpose: bool,
    /// Matrix rows: every row of x, since w is 2-D (`quantized.cpp:2626-2629`).
    m: u32,
    n: u32,
    k: u32,
    /// x's byte offset in its buffer (`x.offset()`).
    x_offset: usize,
    w_offset: usize,
    supports_nax: bool,
    /// `Device::get_architecture_gen()` and the last letter of `get_architecture()`: 'g' base and Pro, 's' Max,
    /// 'd' Ultra, 'p' phone.
    arch_gen: u32,
    arch_size: u8,
    gpu_cores: u32,
};

pub const QmmPlan = struct {
    unit: metal_units.UnitId,
    math_mode: root.MathMode,
    /// Above 1, a split-K kernel writes float32 partial sums and `steel_gemm_splitk_accum` adds them up.
    split_k: u32,
    bits: u32,
    group_size: u32,
    /// The kernel takes M in buffer 7 (all but `affine_qmv` and `affine_qmv_fast`).
    takes_m: bool = true,
    /// Threadgroups.
    grid: [3]u32,
    /// Threads per threadgroup.
    group_dims: [3]u32,
    /// `qmm_splitk_nax` copies an x whose offset is not a multiple of 8 (`quantized.cpp:1572-1592`).
    copy_x: bool,
    kernel_name: KernelName,

    /// Bytes of the float32 partial sums, 0 without split-K.
    pub fn scratchBytes(self: QmmPlan, m: u32, n: u32) ext.Error!usize {
        if (self.split_k == 1) return 0;
        const mn = std.math.mul(usize, m, n) catch return ext.Error.InvalidShape;
        return std.math.mul(usize, mn, @as(usize, self.split_k) * @sizeOf(f32)) catch return ext.Error.InvalidShape;
    }
};

pub const QmmRoute = union(enum) {
    stock: QmmPlan,
    /// The `qmv_quad` route and keys outside the table stay on the existing path.
    legacy_fallback,
};

/// Pack factor of `qmv_fast_k_alignment` (`quantized.cpp:141-153`) for the bits in the table.
fn qmvFastKAlignment(bits: u32) u32 {
    const pack: u32 = switch (bits) {
        6 => 4,
        else => 32 / bits,
    };
    return pack * 2 * 32;
}

/// Stock's `use_qmv_mma` for affine weights (`quantized.cpp:641-694`). Scales are always 2-byte aligned.
fn takesQmvMma(call: QmmCall) bool {
    const ultra = call.arch_size == 'd';
    const min_rows: u32 = if (call.supports_nax)
        (if (call.bits == 4) 4 else 6)
    else if (ultra or call.arch_gen >= 15) 4 else 3;
    if (call.m < min_rows or call.k % 128 != 0) return false;
    if (call.x_offset % 16 != 0 or call.w_offset % 16 != 0) return false;
    if (call.bits == 7) return false;
    if (call.supports_nax) return call.bits >= 3 and call.n >= 512 and call.k >= 1024 and call.n % 32 == 0;
    if (ultra and call.arch_gen >= 15) return call.n >= 4096 and call.k >= 4096 and call.n % 16 == 0;
    const min_nk = @as(u64, 1) << (if (call.arch_gen >= 15) 20 else 21);
    return call.n >= 512 and call.k >= 512 and @as(u64, call.n) * call.k >= min_nk and call.n % 16 == 0;
}

/// Stock's `get_qmv_batch_limit` (`quantized.cpp:89-149`): from this many rows a call is a matrix product.
fn qmvBatchLimit(call: QmmCall) u32 {
    const size: usize = if (call.k <= 2048 and call.n <= 2048) 0 else if (call.k <= 4096 and call.n <= 4096) 1 else 2;
    if (call.arch_size == 'd') return ([_]u32{ 32, 18, 12 })[size];
    if (call.arch_gen >= 17) return ([_]u32{ 33, 25, 13 })[size];
    if (call.arch_gen >= 15) return ([_]u32{ 13, 15, 13 })[size];
    if (call.arch_gen >= 13) return ([_]u32{ 14, 10, if (call.arch_gen == 13 and call.arch_size == 's') 7 else 6 })[size];
    return ([_]u32{ 18, 12, 10 })[size];
}

/// Stock MLX 0.33.0 `dispatch_qmm_t` for the kernels `qs_mlx_quantized_qmm.metal` and
/// `qs_mlx_quantized_qmm_nax.metal` instantiate: bf16 affine at group 64 and 128, 8-bit for matrices, 6- and
/// 8-bit for vectors. This is stock's default route: stock's int8 activation route (`use_qmm_int_nax`) needs
/// `MLX_ENABLE_INT8_QMM`, which is not read here.
pub fn routeQmm(call: QmmCall) QmmRoute {
    if (call.mode != .affine or call.dtype != .bfloat16 or !call.transpose) return .legacy_fallback;
    if (call.group_size != 64 and call.group_size != 128) return .legacy_fallback;
    if (call.bits != 6 and call.bits != 8) return .legacy_fallback;
    if (call.m == 0 or call.n == 0) return .legacy_fallback;
    // quantized.cpp:2489-2508
    if (call.m <= 16 and takesQmvMma(call)) return .{ .stock = if (call.supports_nax) qmvNaxPlan(call) else qmvMmaPlan(call) };

    const nq = root.mlx_nax_qmm;
    const vector_limit = qmvBatchLimit(call);
    const nax_splitk = nq.useQmmNaxSplitKForGroup(call.supports_nax, call.m, call.n, call.k, call.group_size);
    // quantized.cpp:2517-2536: the mid-row route.
    const mid_rows = call.m >= 8 and call.m < vector_limit and @as(u64, call.m) * call.n >= 16384 and nax_splitk;
    if (call.m < vector_limit and !mid_rows) return routeQmv(call);
    if (call.bits != 8) return .legacy_fallback;

    if (nax_splitk) {
        // quantized.cpp:1557-1712: qmm_splitk_nax, whose x is aligned by a copy when it is not.
        const split_k = nq.qmmNaxKPartitionsForGroup(call.gpu_cores, call.m, call.n, call.k, call.group_size);
        return .{ .stock = qmmNaxPlan(call, split_k, true) };
    }
    // quantized.cpp:1749-1772: the non-NAX split-K route, when it picks more than one partition.
    const tgs: u64 = @as(u64, root.types.ceilDiv(call.n, 32)) * root.types.ceilDiv(call.m, 32);
    const k_align = @max(call.group_size, 32);
    var split_k: u64 = @min(@max(1, 512 / tgs), call.k / k_align);
    while (split_k > 1 and call.k % (split_k * k_align) != 0) split_k -= 1;
    if (split_k > 1) return .{ .stock = qmmSplitKPlan(call, @intCast(split_k)) };
    // quantized.cpp:1419-1442: qmm takes the NAX kernel when K is a multiple of 64, which it is at these group sizes.
    return .{ .stock = if (call.supports_nax) qmmNaxPlan(call, 1, false) else qmmPlainPlan(call) };
}

/// `qmv_mma` with the tensor units (`quantized.cpp:728-809`): wk 8, bn 32.
fn qmvNaxPlan(call: QmmCall) QmmPlan {
    return .{
        .unit = .kg_gather_quantized_qmm_nax,
        .math_mode = .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .grid = .{ call.n / 32, 1, 1 },
        .group_dims = .{ 32, 8, 1 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmv_nax_{s}_gs_{d}_b_{d}_hgs_0_wk_8_bn_32", .{ call.dtype.typeString(), call.group_size, call.bits }),
    };
}

/// `qmv_mma` without the tensor units (`quantized.cpp:728-809`).
fn qmvMmaPlan(call: QmmCall) QmmPlan {
    const tm: u32 = if (call.m > 8) 2 else 1;
    const bn: u32 = if (call.arch_gen < 15 and tm == 1 and call.n % 32 == 0) 32 else 16;
    return .{
        .unit = .kg_gather_quantized_qmm,
        .math_mode = .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .grid = .{ call.n / bn, 1, 1 },
        .group_dims = .{ 32, 4, 1 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmv_mma_{s}_gs_{d}_b_{d}_hgs_0_wk_4_bn_{d}_tm_{d}", .{ call.dtype.typeString(), call.group_size, call.bits, bn, tm }),
    };
}

/// `qmm` without the tensor units (`quantized.cpp:1442-1522`).
fn qmmPlainPlan(call: QmmCall) QmmPlan {
    return .{
        .unit = .kg_gather_quantized_qmm,
        .math_mode = .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .grid = .{ root.types.ceilDiv(call.n, 32), root.types.ceilDiv(call.m, 32), 1 },
        .group_dims = .{ 32, 2, 2 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmm_t_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32", .{ call.dtype.typeString(), call.group_size, call.bits, @intFromBool(call.n % 32 == 0) }),
    };
}

/// Stock's `dispatch_qmv` (`quantized.cpp:2409-2468`) for a 2-D w.
fn routeQmv(call: QmmCall) QmmRoute {
    // quantized.cpp:2426-2431: `qmv_quad`, for power-of-two bits only, is not in the table.
    if ((call.k == 128 or call.k == 64) and std.math.isPowerOfTwo(call.bits)) return .legacy_fallback;
    const type_string = call.dtype.typeString();
    const tiles_n = root.types.ceilDiv(call.n, 8);
    // quantized.cpp:545-548: affine `qmv_wide` from generation 15 on.
    if (call.m >= 2 and call.arch_gen >= 15) {
        // quantized.cpp:569-588
        const n_tiles = root.types.ceilDiv(call.m, 8);
        const vecs_per_tg = root.types.ceilDiv(call.m, n_tiles);
        return .{ .stock = .{
            .unit = .kg_gather_quantized_qmm,
            .math_mode = .mlx_safe,
            .split_k = 1,
            .bits = call.bits,
            .group_size = call.group_size,
            .grid = .{ root.types.ceilDiv(call.m, vecs_per_tg), tiles_n, 1 },
            .group_dims = .{ 32, 2, 1 },
            .copy_x = false,
            .kernel_name = KernelName.print("affine_qmv_wide_{s}_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_0", .{ type_string, call.group_size, call.bits, vecs_per_tg }),
        } };
    }
    // quantized.cpp:481-512; the narrow tile is nvfp4 only.
    const fast = call.k % qmvFastKAlignment(call.bits) == 0;
    return .{ .stock = .{
        .unit = .kg_gather_quantized_qmm,
        .math_mode = .mlx_safe,
        .split_k = 1,
        .bits = call.bits,
        .group_size = call.group_size,
        .takes_m = false,
        .grid = .{ call.m, tiles_n, 1 },
        .group_dims = .{ 32, 2, 1 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmv{s}_{s}_gs_{d}_b_{d}_hgs_0_batch_0_pr_{d}_r_4", .{
            if (fast) "_fast" else "",
            type_string,
            call.group_size,
            call.bits,
            @intFromBool(fast and call.n % 8 != 0),
        }),
    } };
}

/// Kernel choice of `qmm_nax` (`quantized.cpp:1043-1098`) and `qmm_splitk_nax` (`:1594-1610, 1635-1652`).
fn qmmNaxPlan(call: QmmCall, split_k: u32, align_x: bool) QmmPlan {
    const aligned_n = call.n % 64 == 0;
    const x_aligned = call.x_offset % 8 == 0;
    // use_qmm_t_nax_staged (quantized.cpp:1022-1025)
    const staged = aligned_n and (x_aligned or align_x);
    const bm: u32 = if (staged or call.m > 32) 64 else 32;
    const wm: u32 = if (staged) 4 else 2;
    const wn: u32 = if (staged) 1 else 2;
    return .{
        .unit = .kg_gather_quantized_qmm_nax,
        .math_mode = .mlx_safe,
        .split_k = split_k,
        .bits = call.bits,
        .group_size = call.group_size,
        .grid = .{ root.types.ceilDiv(call.n, 64), root.types.ceilDiv(call.m, bm), split_k },
        .group_dims = if (staged) .{ 32 * wm, 1, 1 } else .{ 32, wn, wm },
        .copy_x = align_x and !x_aligned,
        .kernel_name = KernelName.print("affine_qmm_t_nax{s}_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_{d}_bn_64_wm_{d}_wn_{d}", .{
            if (split_k > 1) "_splitk" else "",
            call.dtype.typeString(),
            call.group_size,
            call.bits,
            @intFromBool(aligned_n),
            bm,
            wm,
            wn,
        }),
    };
}

/// Kernel choice of `qmm_splitk` without the tensor units (`quantized.cpp:1800-1826`).
fn qmmSplitKPlan(call: QmmCall, split_k: u32) QmmPlan {
    return .{
        .unit = .kg_gather_quantized_qmm,
        .math_mode = .mlx_safe,
        .split_k = split_k,
        .bits = call.bits,
        .group_size = call.group_size,
        .grid = .{ root.types.ceilDiv(call.n, 32), root.types.ceilDiv(call.m, 32), split_k },
        .group_dims = .{ 32, 2, 2 },
        .copy_x = false,
        .kernel_name = KernelName.print("affine_qmm_t_splitk_{s}_gs_{d}_b_{d}_hgs_0_alN_{d}_batch_0_bm_32_bn_32", .{
            call.dtype.typeString(),
            call.group_size,
            call.bits,
            @intFromBool(call.n % 32 == 0),
        }),
    };
}

const QmmArg = enum { w, scales, biases, x, y };
const QmmKernel = enum { nax, plain };
const QmmDims = struct { m: u32, n: u32, k: u32, split_k: u32, bits: u32, group_size: u32 };

const QMM_NAX_KERNELS: [16][:0]const u8 = blk: {
    var out: [16][:0]const u8 = undefined;
    for ([_]u32{ 64, 128 }, 0..) |gs, g| {
        for ([_][]const u8{
            "_gs_{d}_b_8_hgs_0_alN_0_batch_0_bm_32_bn_64_wm_2_wn_2",
            "_gs_{d}_b_8_hgs_0_alN_1_batch_0_bm_32_bn_64_wm_2_wn_2",
            "_gs_{d}_b_8_hgs_0_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2",
            "_gs_{d}_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2",
            "_gs_{d}_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1",
            "_splitk",
        }, 0..) |fmt, i| out[g * 6 + i] = if (i == 5)
            std.fmt.comptimePrint("affine_qmm_t_nax_splitk_bfloat16_t_gs_{d}_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", .{gs})
        else
            std.fmt.comptimePrint("affine_qmm_t_nax_bfloat16_t" ++ fmt, .{gs});
    }
    for ([_][2]u32{ .{ 64, 6 }, .{ 64, 8 }, .{ 128, 6 }, .{ 128, 8 } }, 12..) |k, i|
        out[i] = std.fmt.comptimePrint("affine_qmv_nax_bfloat16_t_gs_{d}_b_{d}_hgs_0_wk_8_bn_32", .{ k[0], k[1] });
    break :blk out;
};

const QMM_PLAIN_KERNELS: [60][:0]const u8 = blk: {
    @setEvalBranchQuota(40_000);
    var out: [60][:0]const u8 = undefined;
    var i: usize = 0;
    for ([_]u32{ 64, 128 }) |gs| {
        for ([_]u32{ 0, 1 }) |al| {
            out[i] = std.fmt.comptimePrint("affine_qmm_t_splitk_bfloat16_t_gs_{d}_b_8_hgs_0_alN_{d}_batch_0_bm_32_bn_32", .{ gs, al });
            out[i + 1] = std.fmt.comptimePrint("affine_qmm_t_bfloat16_t_gs_{d}_b_8_hgs_0_alN_{d}_batch_0_bm_32_bn_32", .{ gs, al });
            i += 2;
        }
        for ([_]u32{ 6, 8 }) |b| {
            for ([_][]const u8{ "16_tm_1", "16_tm_2", "32_tm_1" }) |bn_tm| {
                out[i] = std.fmt.comptimePrint("affine_qmv_mma_bfloat16_t_gs_{d}_b_{d}_hgs_0_wk_4_bn_{s}", .{ gs, b, bn_tm });
                i += 1;
            }
            out[i] = std.fmt.comptimePrint("affine_qmv_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_0_r_4", .{ gs, b });
            i += 1;
            for ([_]u32{ 0, 1 }) |pr| {
                out[i] = std.fmt.comptimePrint("affine_qmv_fast_bfloat16_t_gs_{d}_b_{d}_hgs_0_batch_0_pr_{d}_r_4", .{ gs, b, pr });
                i += 1;
            }
            for (2..9) |nv| {
                out[i] = std.fmt.comptimePrint("affine_qmv_wide_bfloat16_t_gs_{d}_b_{d}_hgs_0_nv_{d}_kl_8_batch_0", .{ gs, b, nv });
                i += 1;
            }
        }
    }
    std.debug.assert(i == out.len);
    break :blk out;
};

fn qmmDims(facts: *const op_contract.Facts(QmmArg), d: QmmDims) op_contract.Error!op_contract.Need(QmmArg, QmmDims) {
    if (d.m == 0 or d.n == 0 or d.k == 0 or d.split_k == 0 or d.k % d.split_k != 0) return error.InvalidShape;
    // The split-K kernels write float32 partial sums; the others write the result.
    if ((facts.get(.y).?.dtype == .float32) != (d.split_k > 1)) return error.InvalidDType;
    const groups = try op_contract.checkedMulU64(d.n, d.k / d.group_size);
    return .{ .dims = d, .elems = .init(.{
        .w = try op_contract.checkedMulU64(d.n, @as(u64, d.k) * d.bits / 32),
        .scales = groups,
        .biases = groups,
        .x = try op_contract.checkedMulU64(d.m, d.k),
        .y = try op_contract.checkedMulU64(try op_contract.checkedMulU64(d.m, d.n), d.split_k),
    }) };
}

fn stockArg(comptime Kernel: type, role: op_contract.OperandRole, dtypes: op_contract.DTypeSet) op_contract.ArgContract(Kernel) {
    return .{
        .role = role,
        .required = true,
        .rank = op_contract.Rank.any,
        .dtypes = dtypes,
        .dtype_as = null,
        .layout = .initFill(.row_contiguous),
        .extent = .exact,
        .in_place_with = null,
    };
}

const qmm_contract: op_contract.OpContract(QmmArg, QmmKernel, QmmDims, QmmDims) = .{
    .args = .init(.{
        .w = stockArg(QmmKernel, .buffer_ro, .only(.uint32)),
        .scales = stockArg(QmmKernel, .buffer_ro, .only(.bfloat16)),
        .biases = stockArg(QmmKernel, .buffer_ro, .only(.bfloat16)),
        .x = stockArg(QmmKernel, .buffer_ro, .only(.bfloat16)),
        .y = stockArg(QmmKernel, .buffer_wo, .fromSlice(&.{ .bfloat16, .float32 })),
    }),
    .kernels = .init(.{ .nax = &QMM_NAX_KERNELS, .plain = &QMM_PLAIN_KERNELS }),
    .dims = qmmDims,
};

const SplitKAccumArg = enum { partials, y };
const SplitKAccumRoute = enum { accum };
const SplitKAccumDims = struct { m: u32, n: u32, split_k: u32 };
/// Both kinds of GPU run this kernel, so it lives in the unit that compiles without Metal 4.
pub const SPLITK_ACCUM_UNIT: metal_units.UnitId = .kg_gather_quantized_qmm;
const SPLITK_ACCUM_KERNEL: [:0]const u8 = "steel_gemm_splitk_accum_bfloat16_float32";

fn splitKAccumDims(facts: *const op_contract.Facts(SplitKAccumArg), d: SplitKAccumDims) op_contract.Error!op_contract.Need(SplitKAccumArg, SplitKAccumDims) {
    _ = facts;
    if (d.m == 0 or d.n == 0 or d.split_k < 2) return error.InvalidShape;
    const mn = try op_contract.checkedMulU64(d.m, d.n);
    return .{ .dims = d, .elems = .init(.{ .partials = try op_contract.checkedMulU64(mn, d.split_k), .y = mn }) };
}

const splitk_accum_contract: op_contract.OpContract(SplitKAccumArg, SplitKAccumRoute, SplitKAccumDims, SplitKAccumDims) = .{
    .args = .init(.{
        .partials = stockArg(SplitKAccumRoute, .buffer_ro, .only(.float32)),
        .y = stockArg(SplitKAccumRoute, .buffer_wo, .only(.bfloat16)),
    }),
    .kernels = .init(.{ .accum = &.{SPLITK_ACCUM_KERNEL} }),
    .dims = splitKAccumDims,
};

/// Encodes `qmv` (`quantized.cpp:525-543`), `qmv_wide` (`:616-638`), `qmv_mma` (`:791-809`), `qmm_nax` (`:1100-1131`), or `qmm_splitk_nax` (`:1670-1711`) or `qmm_splitk`
/// (`:1838-1867`) with its partition sum. x's offset is a multiple of 8 when `plan.copy_x` was set.
pub fn encodeQmm(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: QmmPlan,
    x: ext.Tensor,
    w: ext.Tensor,
    scales: ext.Tensor,
    biases: ext.Tensor,
    partials: ?ext.Tensor,
    y_out: ext.Tensor,
    m_rows: u32,
    n: i32,
    k: i32,
) ext.Error!void {
    if (n <= 0 or k <= 0) return ext.Error.InvalidShape;
    const m = std.math.cast(i32, m_rows) orelse return ext.Error.InvalidShape;
    const split_k: i32 = @intCast(plan.split_k);
    const dst = if (plan.split_k > 1) partials orelse return ext.Error.InvalidShape else y_out;
    const facts: op_contract.Facts(QmmArg) = .init(.{
        .w = w.facts(),
        .scales = scales.facts(),
        .biases = biases.facts(),
        .x = x.facts(),
        .y = dst.facts(),
    });
    const kernel: QmmKernel = if (plan.unit == .kg_gather_quantized_qmm) .plain else .nax;
    const v = try op_contract.validate(&qmm_contract, kernel, &facts, .{
        .m = m_rows,
        .n = @intCast(n),
        .k = @intCast(k),
        .split_k = plan.split_k,
        .bits = plan.bits,
        .group_size = plan.group_size,
    });
    const pso = try ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, metal_units.get(plan.unit).source, plan.kernel_name.sliceZ(), plan.math_mode, &.none);
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(w, 0);
    try enc.setTensorReadOnly(scales, 1);
    try enc.setTensorReadOnly(biases, 2);
    try enc.setTensorReadOnly(x, 3);
    try enc.setTensor(dst, 4);
    try enc.setValue(i32, &k, 5);
    try enc.setValue(i32, &n, 6);
    if (plan.takes_m) try enc.setValue(i32, &m, 7);
    const partition_stride: i32 = if (plan.split_k > 1) std.math.mul(i32, m, n) catch return ext.Error.InvalidShape else 0;
    if (plan.split_k > 1) {
        const k_partition = @divExact(k, split_k);
        try enc.setValue(i32, &k_partition, 8);
        try enc.setValue(i32, &partition_stride, 9);
    }
    try enc.launchThreadgroups(v.ticket(), plan.grid, plan.group_dims);
    if (plan.split_k == 1) return;

    enc.memoryBarrierBuffers();
    const accum_facts: op_contract.Facts(SplitKAccumArg) = .init(.{ .partials = dst.facts(), .y = y_out.facts() });
    const accum_v = try op_contract.validate(&splitk_accum_contract, .accum, &accum_facts, .{ .m = m_rows, .n = @intCast(n), .split_k = plan.split_k });
    const accum = try ctx.pipelines.getOrCompileStaticFc(ctx.dev, .msl, metal_units.get(SPLITK_ACCUM_UNIT).source, SPLITK_ACCUM_KERNEL, plan.math_mode, &.none);
    try enc.bindPipeline(accum_v.ticket(), accum);
    try enc.setTensorReadOnly(dst, 0);
    try enc.setTensor(y_out, 1);
    try enc.setValue(i32, &split_k, 2);
    try enc.setValue(i32, &partition_stride, 3);
    try enc.setValue(i32, &n, 4);
    const grid: [3]u32 = .{ @intCast(n), m_rows, 1 };
    try enc.launchThreads(accum_v.ticket(), grid, root.mlx_nax_qmm.getBlockDims2d(grid[0], grid[1], accum.max_tg_threads));
}
