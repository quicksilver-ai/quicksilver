// SPDX-License-Identifier: Apache-2.0
//! 1-to-1 port of Stock MLX v0.33.0 FFT frontend (`mlx/fft.cpp`), Metal GPU backend
//! (`mlx/backend/metal/fft.cpp`), CPU fallback (`mlx/backend/cpu/fft.cpp`), and complex64
//! Metal copy/unary/binary helpers (`qs_mlx_fft.metal`, `qs_mlx_copy.metal`,
//! `qs_mlx_all_unary.metal`, `qs_mlx_all_binary.metal`, #1369).
//!
//! Structure follows the two-stage Stock MLX routing contract:
//! 1. Stock MLX v0.33.0 decision functions ported 1-to-1:
//!    - `supported_radices`, `prime_factors`, `next_fast_n`
//!    - `plan_stockham_fft`, `plan_fft`, `compute_elems_per_thread`
//!    - `mod_exp`, `primitive_root`, `compute_raders_constants`, `compute_bluestein_constants`
//!    - `fft_supports_inplace`, `fft_scale_factor`
//! 2. Metal kernel dispatch validated via `op_contract` in `.mlx_stock` mode with exact
//!    per-kernel function constants matching `fft.h:23-50`.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const mlx = @import("mlx.zig");
const linalg = @import("linalg.zig");
const host_libm = @import("host_libm.zig");
const HostView = mlx.host_view.HostView;
const stock_binary = @import("stock_binary.zig");
const stock_copy = @import("stock_copy.zig");
const stock_unary = @import("stock_unary.zig");
const pocketfft = @import("pocketfft.zig");

const mlx_array = mlx.mlx_array;
const mlx_dtype = mlx.mlx_dtype;
const mlx_stream = mlx.mlx_stream;
const mlx_fft_norm = mlx.mlx_fft_norm;
const LogicalBox = mlx.LogicalBox;
const TensorLayout = mlx.TensorLayout;
const LayoutFlags = mlx.LayoutFlags;
const MAX_DIMS = ext.types.MAX_DIMS;
const Complex = pocketfft.Complex;

// ── Stock MLX v0.33.0 constants (`mlx/backend/metal/fft.cpp:24-35`) ─────────

pub const MAX_STOCKHAM_FFT_SIZE: i32 = 4096;
pub const MAX_RADER_FFT_SIZE: i32 = 2048;
pub const MAX_BLUESTEIN_FFT_SIZE: i32 = 2048;
pub const MIN_THREADGROUP_MEM_SIZE: i32 = 256;
pub const MIN_COALESCE_WIDTH: i32 = 4;
pub const BLUESTEIN_TWIDDLE_TABLE_FFT_SIZE: i32 = 4096;
pub const BLUESTEIN_TWIDDLE_TABLE_SIZE: i32 = 584;
pub const MIN_BLUESTEIN_TWIDDLE_TABLE_BATCH: i32 = 1024;

/// Stock `supported_radices()` (`mlx/backend/metal/fft.cpp:36-39`).
pub const SUPPORTED_RADICES = [_]i32{ 13, 11, 8, 7, 6, 5, 4, 3, 2 };
const NUM_RADICES = SUPPORTED_RADICES.len;

pub const FourStepParams = struct {
    required: bool = false,
    first_step: bool = true,
    n1: i32 = 0,
    n2: i32 = 0,
};

pub const FFTPlan = struct {
    n: i32 = 0,
    stockham: [NUM_RADICES]i32 = @splat(0),
    rader: [NUM_RADICES]i32 = @splat(0),
    rader_n: i32 = 1,
    bluestein_n: i32 = -1,
    four_step: bool = false,
    n1: i32 = 0,
    n2: i32 = 0,
};

inline fn isPowerOf2(n: i32) bool {
    return n > 0 and (n & (n - 1)) == 0;
}

/// Stock `next_power_of_2(n)` (`mlx/backend/metal/utils.h`).
pub fn nextPowerOf2(n: i32) i32 {
    if (n <= 1) return 1;
    var p: i32 = 1;
    while (p < n) : (p <<= 1) {}
    return p;
}

pub fn nextFastN(n: i32) i32 {
    return nextPowerOf2(n);
}

fn isSupportedRadix(factor: i32) bool {
    for (SUPPORTED_RADICES) |r| {
        if (factor == r) return true;
    }
    return false;
}

const FactorList = struct {
    items: [64]i32 = undefined,
    len: usize = 0,
    fn push(self: *FactorList, f: i32) void {
        self.items[self.len] = f;
        self.len += 1;
    }

    fn slice(self: *const FactorList) []const i32 {
        return self.items[0..self.len];
    }
};

/// Stock `prime_factors(n)` (`mlx/backend/metal/fft.cpp:41-55`).
pub fn primeFactors(n_in: i32) FactorList {
    var out: FactorList = .{};
    var n: i64 = n_in;
    var z: i64 = 2;
    while (z * z <= n) {
        if (@rem(n, z) == 0) {
            out.push(@intCast(z));
            n = @divTrunc(n, z);
        } else {
            z += 1;
        }
    }
    if (n > 1) out.push(@intCast(n));
    return out;
}

/// Stock `plan_stockham_fft(n)` (`mlx/backend/metal/fft.cpp:93-114`).
pub fn planStockhamFft(n_in: i32) ext.Error![NUM_RADICES]i32 {
    var plan: [NUM_RADICES]i32 = @splat(0);
    var n = n_in;
    const orig_n = n;
    if (n == 1) return plan;
    for (SUPPORTED_RADICES, 0..) |radix, i| {
        // Manually tuned radices for powers of 2
        if (isPowerOf2(orig_n) and orig_n < 512 and radix > 4) continue;
        while (@rem(n, radix) == 0) {
            plan[i] += 1;
            n = @divTrunc(n, radix);
            if (n == 1) return plan;
        }
    }
    return ext.Error.UnsupportedOperation;
}

/// Stock `plan_fft(n)` (`mlx/backend/metal/fft.cpp:116-188`).
pub fn planFft(n: i32) ext.Error!FFTPlan {
    var plan: FFTPlan = .{ .n = n };
    const factors = primeFactors(n);
    var remaining_n = n;

    // Four Step FFT when N is too large for shared mem.
    if (n > MAX_STOCKHAM_FFT_SIZE and isPowerOf2(n)) {
        plan.four_step = true;
        plan.n2 = if (n > 65536) 1024 else 64;
        plan.n1 = @divTrunc(n, plan.n2);
        if (plan.n1 > MAX_STOCKHAM_FFT_SIZE) {
            plan.n1 = MAX_STOCKHAM_FFT_SIZE;
            plan.n2 = @divTrunc(n, plan.n1);
        }
        if (plan.n2 > MAX_STOCKHAM_FFT_SIZE) {
            return ext.Error.UnsupportedOperation;
        }
        return plan;
    } else if (n > MAX_STOCKHAM_FFT_SIZE) {
        // The padded length would be a power of two that the branch above refuses.
        if (n > MAX_STOCKHAM_FFT_SIZE * MAX_STOCKHAM_FFT_SIZE / 2) return ext.Error.UnsupportedOperation;
        plan.four_step = true;
        plan.bluestein_n = nextFastN(2 * n - 1);
        return plan;
    }

    for (factors.slice()) |factor| {
        if (!isSupportedRadix(factor)) {
            if (plan.rader_n > 1 or n > MAX_RADER_FFT_SIZE) {
                plan.four_step = n > MAX_BLUESTEIN_FFT_SIZE;
                plan.bluestein_n = nextFastN(2 * n - 1);
                plan.stockham = try planStockhamFft(plan.bluestein_n);
                plan.rader = @splat(0);
                return plan;
            }
            const rader_factors = primeFactors(factor - 1);
            for (rader_factors.slice()) |rf| {
                if (!isSupportedRadix(rf)) {
                    plan.four_step = n > MAX_BLUESTEIN_FFT_SIZE;
                    plan.bluestein_n = nextFastN(2 * n - 1);
                    plan.stockham = try planStockhamFft(plan.bluestein_n);
                    plan.rader = @splat(0);
                    return plan;
                }
            }
            plan.rader = try planStockhamFft(factor - 1);
            plan.rader_n = factor;
            remaining_n = @divTrunc(remaining_n, factor);
        }
    }

    plan.stockham = try planStockhamFft(remaining_n);
    return plan;
}

/// Stock `compute_elems_per_thread(plan)` (`mlx/backend/metal/fft.cpp:190-238`).
pub fn computeElemsPerThread(plan: FFTPlan) i32 {
    const n = plan.n;
    // Collect unique used radices in ascending order (matching std::set<int>).
    var used_mask: u16 = 0;
    for (0..NUM_RADICES) |i| {
        if (plan.stockham[i] > 0 or plan.rader[i] > 0) {
            used_mask |= @as(u16, 1) << @intCast(SUPPORTED_RADICES[i]);
        }
    }
    const has = struct {
        inline fn bit(m: u16, r: u4) bool {
            return (m & (@as(u16, 1) << r)) != 0;
        }
    }.bit;

    if (has(used_mask, 7) and (has(used_mask, 11) or has(used_mask, 13))) return 7;
    if (has(used_mask, 11) and has(used_mask, 13)) return 11;

    if (n == 3159) return 13;
    if (n == 3645) return 5;
    if (n == 3969) return 7;
    if (n == 1982) return 5;

    var sorted: [NUM_RADICES]i32 = undefined;
    var count: usize = 0;
    for (2..14) |r| {
        if (has(used_mask, @intCast(r))) {
            sorted[count] = @intCast(r);
            count += 1;
        }
    }
    if (count == 0) return 1;
    if (count == 1) return sorted[0];
    if (count == 2) {
        if (has(used_mask, 11) or has(used_mask, 13)) {
            return @divTrunc(sorted[0] + sorted[1], 2);
        }
        return sorted[1];
    }
    return sorted[1];
}

/// Stock `mod_exp(x, y, n)` (`mlx/backend/metal/fft.cpp:241-251`).
pub fn modExp(x_in: i32, y_in: i32, n: i32) i32 {
    var out: i64 = 1;
    var x: i64 = x_in;
    var y: i32 = y_in;
    const mod: i64 = n;
    while (y != 0) {
        if ((y & 1) != 0) out = @rem(out * x, mod);
        y >>= 1;
        x = @rem(x * x, mod);
    }
    return @intCast(out);
}

/// Stock `primitive_root(n)` (`mlx/backend/metal/fft.cpp:253-270`).
pub fn primitiveRoot(n: i32) i32 {
    const factors = primeFactors(n - 1);
    var r: i32 = 2;
    while (r < n - 1) : (r += 1) {
        var found = true;
        for (factors.slice()) |factor| {
            if (modExp(r, @divTrunc(n - 1, factor), n) == 1) {
                found = false;
                break;
            }
        }
        if (found) return r;
    }
    return mlx.failOp("primitiveRoot", "invalid argument", &.{});
}

/// Stock `fft_supports_inplace(n)` (`mlx/backend/metal/fft.cpp:967-973`).
pub fn fftSupportsInplace(n: i32) bool {
    if (n == 1) return false;
    const plan = planFft(n) catch return false;
    return !plan.four_step or plan.bluestein_n == -1;
}

/// Stock `fft_scale_factor(n, norm, inverse)` (`mlx/fft.cpp:15-31`).
pub fn fftScaleFactor(n_vals: []const i32, norm: mlx_fft_norm, inverse: bool) ext.Error!f64 {
    @setFloatMode(.strict);
    if (n_vals.len == 0) return 1.0;
    var n_elements: f64 = 1.0;
    for (n_vals) |v| n_elements *= @as(f64, @floatFromInt(v));
    return switch (norm) {
        .backward => 1.0,
        .ortho => if (inverse) @sqrt(n_elements) else 1.0 / @sqrt(n_elements),
        .forward => if (inverse) n_elements else 1.0 / n_elements,
        _ => ext.Error.InvalidShape,
    };
}

// ── Stock complex64 Metal copy / unary / binary helpers (op_contract) ───────

fn dtypeName(dt: mlx_dtype) ext.Error![]const u8 {
    if (dt == .complex64) return "complex64";
    const qs_dt = try mlx.toQsDType(dt);
    return stock_binary.type_to_name(qs_dt);
}

fn carrierDType(dt: mlx_dtype) ext.Error!ext.DType {
    if (dt == .complex64) return .uint64;
    return mlx.toQsDType(dt);
}

fn dtypeBytes(dt: mlx_dtype) usize {
    return mlx.mlx_dtype_size(dt);
}

fn contiguousLayout(dims: []const i32) ext.Error!TensorLayout {
    const tmp = try ext.Tensor.initContiguous(null, 0, null, dims, .uint64);
    return .{
        .ndim = tmp.ndim,
        .shape = tmp.shape,
        .strides = tmp.strides,
        .data_size = tmp.elemCount(),
        .flags = LayoutFlags.forContiguous(dims),
    };
}

fn allocLogicalGpuWithLayout(layout: TensorLayout, dt: mlx_dtype, gpu_only: bool) ext.Error!*LogicalBox {
    if (dt == .complex64) return mlx.allocGpuComplex64BoxWithLayout(layout, gpu_only);
    const qs_dt = try mlx.toQsDType(dt);
    return mlx.allocGpuDeviceBoxWithLayout(layout, qs_dt, gpu_only);
}

fn allocLogicalGpuContiguous(dims: []const i32, dt: mlx_dtype, gpu_only: bool) ext.Error!*LogicalBox {
    return allocLogicalGpuWithLayout(try contiguousLayout(dims), dt, gpu_only);
}

// -- Complex64 copy/cast/fill via `kg_ops_mlx_copy` --------------------------

const CopyComplexArg = enum { src, dst };
const StockRoute = enum { stock };
const CopyDims = struct { total: u64 };

fn copyDimsFn(_: *const op_contract.Facts(CopyComplexArg), d: CopyDims) op_contract.Error!op_contract.Need(CopyComplexArg, CopyDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .src = 1, .dst = 1 }) };
}

fn comptimeCopyComplexKernelNames(comptime in_name: []const u8, comptime out_name: []const u8) []const [:0]const u8 {
    comptime {
        const same_type = std.mem.eql(u8, in_name, out_name);
        const base_prefixes = [_][]const u8{
            "s",        "s2",       "sn",       "v",         "v2",      "vn",
            "g1",       "g2",       "g3",       "gn2",       "g1large", "g2large",
            "g3large",  "gn4large", "gg1",      "gg2",       "gg3",     "ggn2",
            "gg1large", "gg2large", "gg3large", "ggn4large",
        };
        const dyn_prefixes = [_][]const u8{
            "gg1_dynamic",      "gg2_dynamic",      "gg3_dynamic",      "ggn2_dynamic",
            "gg1large_dynamic", "gg2large_dynamic", "gg3large_dynamic", "ggn4large_dynamic",
        };
        const total = base_prefixes.len + (if (same_type) dyn_prefixes.len else 0);
        var names: [total][:0]const u8 = undefined;
        for (base_prefixes, 0..) |p, i| {
            names[i] = p ++ "_copy" ++ in_name ++ out_name;
        }
        if (same_type) {
            for (dyn_prefixes, 0..) |p, i| {
                names[base_prefixes.len + i] = p ++ "_copy" ++ in_name ++ out_name;
            }
        }
        const out = names;
        return &out;
    }
}

fn copyComplexContract(comptime in_dt: ext.DType, comptime out_dt: ext.DType, comptime in_name: []const u8, comptime out_name: []const u8) op_contract.OpContract(CopyComplexArg, StockRoute, CopyDims, CopyDims) {
    return .{
        .args = .init(.{
            .src = .{
                .role = .buffer_ro,
                .required = false,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(in_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .dst = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(out_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = comptimeCopyComplexKernelNames(in_name, out_name) }),
        .dims = copyDimsFn,
    };
}

const ComplexCopyPlan = struct {
    in_mlx: mlx_dtype,
    out_mlx: mlx_dtype,
    ctype: stock_copy.CopyType,
    large: bool,
    dynamic: bool = false,
    wpt: u32,
    total: u64,
    collapsed: stock_binary.CollapsedBinary = .{},
    fn_buf: [64]u8 = @splat(0),
    fn_len: u8 = 0,
    fn fnNameZ(self: *const ComplexCopyPlan) [:0]const u8 {
        return self.fn_buf[0..self.fn_len :0];
    }
};

fn planComplexCopy(
    in_mlx: mlx_dtype,
    out_mlx: mlx_dtype,
    data_shape: []const i32,
    strides_in: []const i64,
    strides_out: []const i64,
    in_data_size: u64,
    out_data_size: u64,
    ctype: stock_copy.CopyType,
) ext.Error!ComplexCopyPlan {
    return planComplexCopyOpt(in_mlx, out_mlx, data_shape, strides_in, strides_out, in_data_size, out_data_size, ctype, false);
}

fn planComplexCopyOpt(
    in_mlx: mlx_dtype,
    out_mlx: mlx_dtype,
    data_shape: []const i32,
    strides_in: []const i64,
    strides_out: []const i64,
    in_data_size: u64,
    out_data_size: u64,
    ctype: stock_copy.CopyType,
    dynamic: bool,
) ext.Error!ComplexCopyPlan {
    if (ctype == .GeneralGeneral and in_mlx != out_mlx) return ext.Error.InvalidDType;
    if (data_shape.len > MAX_DIMS) return ext.Error.InvalidShape;

    var plan: ComplexCopyPlan = .{
        .in_mlx = in_mlx,
        .out_mlx = out_mlx,
        .ctype = ctype,
        .large = false,
        .dynamic = dynamic,
        .wpt = 1,
        .total = out_data_size,
    };

    var pfx_buf: [24]u8 = undefined;
    var pfx_len: usize = 0;

    if (ctype == .General or ctype == .GeneralGeneral) {
        if (data_shape.len == 0) {
            plan.collapsed = .{
                .ndim = 1,
                .shape = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
                .a_strides = @splat(0),
                .b_strides = @splat(0),
            };
            plan.total = 1;
        } else {
            plan.collapsed = stock_binary.collapse_contiguous_dims(
                data_shape,
                strides_in,
                strides_out,
                strides_out,
                std.math.maxInt(i32),
            );
            var tot: u64 = 1;
            for (0..plan.collapsed.ndim) |i| {
                const d: i32 = plan.collapsed.shape[i];
                if (d < 0) return ext.Error.InvalidShape;
                tot = std.math.mul(u64, tot, @intCast(d)) catch return ext.Error.InvalidShape;
            }
            plan.total = tot;
        }
        var max_in: i128 = 0;
        var max_out: i128 = 0;
        for (0..plan.collapsed.ndim) |i| {
            const span: i128 = @as(i128, @max(plan.collapsed.shape[i] - 1, 0));
            max_in += span * @as(i128, @intCast(@abs(plan.collapsed.a_strides[i])));
            max_out += span * @as(i128, @intCast(@abs(plan.collapsed.b_strides[i])));
        }
        plan.large = (in_data_size > std.math.maxInt(i32)) or
            (out_data_size > std.math.maxInt(i32)) or
            (max_in > std.math.maxInt(i32)) or
            (max_out > std.math.maxInt(i32));

        const base = if (ctype == .General) "g" else "gg";
        @memcpy(pfx_buf[pfx_len .. pfx_len + base.len], base);
        pfx_len += base.len;
        if (plan.collapsed.ndim <= 3) {
            pfx_buf[pfx_len] = @as(u8, '0') + @as(u8, @intCast(plan.collapsed.ndim));
            pfx_len += 1;
            plan.wpt = 1;
        } else {
            plan.wpt = if (plan.large) 4 else 2;
            const np = if (plan.large) "n4" else "n2";
            @memcpy(pfx_buf[pfx_len .. pfx_len + np.len], np);
            pfx_len += np.len;
        }
        if (plan.large) {
            const lg = "large";
            @memcpy(pfx_buf[pfx_len .. pfx_len + lg.len], lg);
            pfx_len += lg.len;
        }
        if (dynamic) {
            const dyn = "_dynamic";
            @memcpy(pfx_buf[pfx_len .. pfx_len + dyn.len], dyn);
            pfx_len += dyn.len;
        }
    } else {
        plan.large = out_data_size > std.math.maxInt(u32);
        const out_bs: u32 = @intCast(dtypeBytes(out_mlx));
        plan.wpt = if (plan.large)
            @max(@as(u32, 1), 8 / out_bs)
        else if (out_data_size < (1 << 16))
            1
        else
            @max(@as(u32, 1), 8 / out_bs);
        const s_pfx: []const u8 = switch (ctype) {
            .Scalar => if (plan.large) "s2" else if (plan.wpt > 1) "sn" else "s",
            .Vector => if (plan.large) "v2" else if (plan.wpt > 1) "vn" else "v",
            else => unreachable,
        };
        @memcpy(pfx_buf[pfx_len .. pfx_len + s_pfx.len], s_pfx);
        pfx_len += s_pfx.len;
    }

    const in_name = try dtypeName(in_mlx);
    const out_name = try dtypeName(out_mlx);
    const written = std.fmt.bufPrint(&plan.fn_buf, "{s}_copy{s}{s}", .{
        pfx_buf[0..pfx_len],
        in_name,
        out_name,
    }) catch return ext.Error.InvalidShape;
    plan.fn_buf[written.len] = 0;
    plan.fn_len = @intCast(written.len);
    return plan;
}

fn dispatchComplexCopyValidated(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: *const ComplexCopyPlan,
    src_t: ?ext.Tensor,
    scalar_u64: u64,
    dst_t: ext.Tensor,
    dynamic_i_off: ?ext.Tensor,
    dynamic_o_off: ?ext.Tensor,
    ticket: anytype,
) ext.Error!void {
    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(.kg_ops_mlx_copy).source,
        plan.fnNameZ(),
        .mlx_stock,
        &.none,
    );
    try enc.bindPipeline(ticket, pso);
    if (src_t) |st| {
        try enc.setTensorReadOnly(st, 0);
    } else {
        var v = scalar_u64;
        try enc.setValue(u64, &v, 0);
    }
    try enc.setTensor(dst_t, 1);

    if (plan.ctype == .General or plan.ctype == .GeneralGeneral) {
        const nd = plan.collapsed.ndim;
        if (nd > 3) try enc.setBytes(@ptrCast(&plan.collapsed.shape), nd * @sizeOf(i32), 2);
        try enc.setBytes(@ptrCast(&plan.collapsed.a_strides), nd * @sizeOf(i64), 3);
        if (plan.ctype == .GeneralGeneral) try enc.setBytes(@ptrCast(&plan.collapsed.b_strides), nd * @sizeOf(i64), 4);
        if (nd > 3) {
            var nd_i: i32 = @intCast(nd);
            try enc.setValue(i32, &nd_i, 5);
        }
        if (plan.dynamic) {
            if (dynamic_i_off) |io| {
                try enc.setTensorReadOnly(io, 6);
            } else {
                var zero_off: i64 = 0;
                try enc.setValue(i64, &zero_off, 6);
            }
            if (dynamic_o_off) |oo| {
                try enc.setTensorReadOnly(oo, 7);
            } else {
                var zero_off: i64 = 0;
                try enc.setValue(i64, &zero_off, 7);
            }
        }
        const raw_dim0: u64 = if (nd > 0) @intCast(plan.collapsed.shape[nd - 1]) else 1;
        const dim1_u64: u64 = if (nd > 1) @intCast(plan.collapsed.shape[nd - 2]) else 1;
        const rest_u64: u64 = plan.total / (raw_dim0 * dim1_u64);
        const dim0_u64: u64 = if (nd > 3) (raw_dim0 + plan.wpt - 1) / plan.wpt else raw_dim0;
        const dim0 = std.math.cast(u32, dim0_u64) orelse return ext.Error.InvalidShape;
        const dim1 = std.math.cast(u32, dim1_u64) orelse return ext.Error.InvalidShape;
        const rest = std.math.cast(u32, rest_u64) orelse return ext.Error.InvalidShape;
        const max_pow2: u5 = if (pso.max_tg_threads >= 1024) 10 else @intCast(std.math.log2_int(u32, pso.max_tg_threads));
        const tg = stock_binary.get_block_dims_common(dim0, dim1, rest, max_pow2);
        try enc.launchThreads(ticket, .{ dim0, dim1, rest }, .{ tg[0], tg[1], tg[2] });
        return;
    }

    if (plan.large) {
        var sz64: i64 = std.math.cast(i64, plan.total) orelse return ext.Error.InvalidShape;
        try enc.setValue(i64, &sz64, 2);
        const nthreads = (plan.total + plan.wpt - 1) / plan.wpt;
        const gx = std.math.cast(u32, nthreads) orelse return ext.Error.InvalidShape;
        try enc.launchThreads(ticket, .{ gx, 1, 1 }, .{ @min(gx, pso.max_tg_threads), 1, 1 });
    } else {
        var sz32: u32 = @intCast(plan.total);
        try enc.setValue(u32, &sz32, 2);
        const nthreads: u32 = @intCast((plan.total + plan.wpt - 1) / plan.wpt);
        try enc.launchThreads(ticket, .{ nthreads, 1, 1 }, .{ @min(nthreads, pso.max_tg_threads), 1, 1 });
    }
}

fn encodeComplexCopyKernel(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: *const ComplexCopyPlan,
    src_t: ?ext.Tensor,
    scalar_u64: u64,
    dst_t: ext.Tensor,
) ext.Error!void {
    return encodeComplexCopyKernelDynamic(ctx, enc, plan, src_t, scalar_u64, dst_t, null, null);
}

fn encodeComplexCopyKernelDynamic(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: *const ComplexCopyPlan,
    src_t: ?ext.Tensor,
    scalar_u64: u64,
    dst_t: ext.Tensor,
    dynamic_i_off: ?ext.Tensor,
    dynamic_o_off: ?ext.Tensor,
) ext.Error!void {
    if (plan.total == 0) return;
    const facts: op_contract.Facts(CopyComplexArg) = .init(.{
        .src = if (src_t) |st| st.facts() else null,
        .dst = dst_t.facts(),
    });
    if (plan.in_mlx == .complex64 and plan.out_mlx == .complex64) {
        @setEvalBranchQuota(100_000);
        const contract = comptime copyComplexContract(.uint64, .uint64, "complex64", "complex64");
        const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = plan.total });
        return dispatchComplexCopyValidated(ctx, enc, plan, src_t, scalar_u64, dst_t, dynamic_i_off, dynamic_o_off, v.ticket());
    }
    if (plan.in_mlx == .complex64) {
        const out_qs = try mlx.toQsDType(plan.out_mlx);
        switch (out_qs) {
            inline else => |c_out| {
                @setEvalBranchQuota(100_000);
                const contract = comptime copyComplexContract(.uint64, c_out, "complex64", stock_binary.type_to_name(c_out));
                const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = plan.total });
                return dispatchComplexCopyValidated(ctx, enc, plan, src_t, scalar_u64, dst_t, dynamic_i_off, dynamic_o_off, v.ticket());
            },
        }
    }
    if (plan.out_mlx == .complex64) {
        const in_qs = try mlx.toQsDType(plan.in_mlx);
        switch (in_qs) {
            inline else => |c_in| {
                @setEvalBranchQuota(100_000);
                const contract = comptime copyComplexContract(c_in, .uint64, stock_binary.type_to_name(c_in), "complex64");
                const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = plan.total });
                return dispatchComplexCopyValidated(ctx, enc, plan, src_t, scalar_u64, dst_t, dynamic_i_off, dynamic_o_off, v.ticket());
            },
        }
    }
    // Both real device dtypes: delegate to `stock_copy`.
    const in_qs = try mlx.toQsDType(plan.in_mlx);
    const out_qs = try mlx.toQsDType(plan.out_mlx);
    const sc_plan: stock_copy.CopyPlan = .{
        .in_dt = in_qs,
        .out_dt = out_qs,
        .ctype = plan.ctype,
        .large = plan.large,
        .dynamic = false,
        .wpt = plan.wpt,
        .total = plan.total,
        .collapsed = plan.collapsed,
        .fn_buf = plan.fn_buf,
        .fn_len = plan.fn_len,
    };
    if (src_t) |st| {
        return stock_copy.encodeCopyInplace(ctx, enc, st, dst_t, &sc_plan);
    }
    return stock_copy.encodeFillScalar(ctx, enc, scalar_u64, dst_t, &sc_plan);
}

fn gpuCopyInplace(src_in: *LogicalBox, dst: *LogicalBox, ctype: stock_copy.CopyType) ext.Error!void {
    const src = if (src_in.meta().dtype == .complex64) try mlx.ensureGpuComplex64Box(src_in) else blk: {
        src_in.retain();
        break :blk src_in;
    };
    defer src.release();

    const sm = src.meta();
    const dm = dst.meta();
    const plan = try planComplexCopy(
        sm.dtype,
        dm.dtype,
        sm.shapeSlice(),
        sm.stridesSlice(),
        dm.stridesSlice(),
        sm.data_size,
        if (ctype == .Vector) sm.data_size else dm.data_size,
        ctype,
    );
    if (plan.total == 0) return;
    const sb = try src.asGpuComplexOrDevice();
    const db = try dst.asGpuComplexOrDevice();
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt_t: ext.Tensor, pl: ComplexCopyPlan) ext.Error!void {
            try encodeComplexCopyKernel(ctx, enc, &pl, st, 0, dt_t);
        }
    };
    try mlx.encodeComplexOp(&.{sb}, &.{db}, Runner.run, .{
        try sb.gpuTensorAllowComplex64(),
        try db.gpuTensorAllowComplex64(),
        plan,
    });
}

fn gpuCopyInplaceWithByteOffset(
    src_in: *LogicalBox,
    dst: *LogicalBox,
    dst_byte_offset: usize,
    ctype: stock_copy.CopyType,
) ext.Error!void {
    const src = if (src_in.meta().dtype == .complex64) try mlx.ensureGpuComplex64Box(src_in) else blk: {
        src_in.retain();
        break :blk src_in;
    };
    defer src.release();

    const sm = src.meta();
    const dm = dst.meta();
    const plan = try planComplexCopy(
        sm.dtype,
        dm.dtype,
        sm.shapeSlice(),
        sm.stridesSlice(),
        dm.stridesSlice(),
        sm.data_size,
        dm.data_size,
        ctype,
    );
    if (plan.total == 0) return;
    const sb = try src.asGpuComplexOrDevice();
    const db = try dst.asGpuComplexOrDevice();
    const dt_adv = try (try db.gpuTensorAllowComplex64()).advanceBytes(dst_byte_offset);
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt_t: ext.Tensor, pl: ComplexCopyPlan) ext.Error!void {
            try encodeComplexCopyKernel(ctx, enc, &pl, st, 0, dt_t);
        }
    };
    try mlx.encodeComplexOp(&.{sb}, &.{db}, Runner.run, .{
        try sb.gpuTensorAllowComplex64(),
        dt_adv,
        plan,
    });
}

pub fn copyComplex64ContiguousGpu(src_in: *LogicalBox) ext.Error!*LogicalBox {
    const src = try mlx.ensureGpuComplex64Box(src_in);
    defer src.release();
    const out = try mlx.allocGpuComplex64Box(src.meta().shapeSlice(), true);
    errdefer out.release();
    if (out.meta().elemCount() == 0) return out;
    const ctype: stock_copy.CopyType = if (src.meta().flags.row_contiguous) .Vector else .General;
    try gpuCopyInplace(src, out, ctype);
    return out;
}

/// GPU strided copy of `src_upd` (broadcast to `slice_shape` with `upd_strides`) into `dst` at
/// `dst_byte_offset` with `dst_strides`, using Stock MLX's `gg*_copycomplex64complex64` kernel.
pub fn gpuCopyComplex64SliceUpdate(
    src_upd: *LogicalBox,
    dst: *LogicalBox,
    slice_shape: []const i32,
    upd_strides: []const i64,
    dst_strides: []const i64,
    dst_byte_offset: usize,
) ext.Error!void {
    const src = try mlx.ensureGpuComplex64Box(src_upd);
    defer src.release();
    const plan = try planComplexCopyOpt(
        .complex64,
        .complex64,
        slice_shape,
        upd_strides,
        dst_strides,
        src.meta().data_size,
        dst.meta().data_size,
        .GeneralGeneral,
        false,
    );
    if (plan.total == 0) return;
    const sb = try src.asGpuComplexOrDevice();
    const db = try dst.asGpuComplexOrDevice();
    const dt_adv = try (try db.gpuTensorAllowComplex64()).advanceBytes(dst_byte_offset);
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt_t: ext.Tensor, pl: ComplexCopyPlan) ext.Error!void {
            try encodeComplexCopyKernel(ctx, enc, &pl, st, 0, dt_t);
        }
    };
    try mlx.encodeComplexOp(&.{sb}, &.{db}, Runner.run, .{
        try sb.gpuTensorAllowComplex64(),
        dt_adv,
        plan,
    });
}

/// GPU dynamic-offset copy (`gg*_dynamic_copycomplex64complex64`) for `mlx_slice_dynamic` and
/// `mlx_slice_update_dynamic` on `complex64`.
pub fn gpuCopyComplex64Dynamic(
    src_in: *LogicalBox,
    dst: *LogicalBox,
    data_shape: []const i32,
    strides_in: []const i64,
    strides_out: []const i64,
    off_in: ?*mlx.ArrayBox,
    off_out: ?*mlx.ArrayBox,
) ext.Error!void {
    const src = try mlx.ensureGpuComplex64Box(src_in);
    defer src.release();
    const plan = try planComplexCopyOpt(
        .complex64,
        .complex64,
        data_shape,
        strides_in,
        strides_out,
        src.meta().data_size,
        dst.meta().data_size,
        .GeneralGeneral,
        true,
    );
    if (plan.total == 0) return;
    const sb = try src.asGpuComplexOrDevice();
    const db = try dst.asGpuComplexOrDevice();
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, dt_t: ext.Tensor, io: ?ext.Tensor, oo: ?ext.Tensor, pl: ComplexCopyPlan) ext.Error!void {
            try encodeComplexCopyKernelDynamic(ctx, enc, &pl, st, 0, dt_t, io, oo);
        }
    };
    const io_t: ?ext.Tensor = if (off_in) |b| try b.gpuTensorAllowComplex64() else null;
    const oo_t: ?ext.Tensor = if (off_out) |b| try b.gpuTensorAllowComplex64() else null;
    if (off_in) |b| {
        if (off_out) |bo| {
            try mlx.encodeComplexOp(&.{ sb, b, bo }, &.{db}, Runner.run, .{ try sb.gpuTensorAllowComplex64(), try db.gpuTensorAllowComplex64(), io_t, oo_t, plan });
        } else {
            try mlx.encodeComplexOp(&.{ sb, b }, &.{db}, Runner.run, .{ try sb.gpuTensorAllowComplex64(), try db.gpuTensorAllowComplex64(), io_t, null, plan });
        }
    } else if (off_out) |bo| {
        try mlx.encodeComplexOp(&.{ sb, bo }, &.{db}, Runner.run, .{ try sb.gpuTensorAllowComplex64(), try db.gpuTensorAllowComplex64(), null, oo_t, plan });
    } else {
        try mlx.encodeComplexOp(&.{sb}, &.{db}, Runner.run, .{ try sb.gpuTensorAllowComplex64(), try db.gpuTensorAllowComplex64(), null, null, plan });
    }
}

pub fn allocFillComplex64Gpu(dims: []const i32, bits: u64) ext.Error!*LogicalBox {
    const out = try mlx.allocGpuComplex64Box(dims, true);
    errdefer out.release();
    const total = out.meta().elemCount();
    if (total == 0) return out;
    const plan = try planComplexCopy(.complex64, .complex64, dims, &.{}, &.{}, 1, total, .Scalar);
    const db = try out.asGpuComplexOrDevice();
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, dt_t: ext.Tensor, pl: ComplexCopyPlan, fill_bits: u64) ext.Error!void {
            try encodeComplexCopyKernel(ctx, enc, &pl, null, fill_bits, dt_t);
        }
    };
    try mlx.encodeComplexOp(&.{}, &.{db}, Runner.run, .{ try db.gpuTensorAllowComplex64(), plan, bits });
    return out;
}

pub fn allocZeroComplex64Gpu(dims: []const i32) ext.Error!*LogicalBox {
    return allocFillComplex64Gpu(dims, 0);
}

pub fn concatenateComplex64(res: *mlx_array, items: []const mlx_array, ax: usize, s: mlx_stream) c_int {
    const first = mlx.logicalBoxFromArrPub(items[0]) orelse return mlx.failOp("mlx_concatenate_axis", "null handle", &.{items[0]});
    const nd: usize = first.meta().ndim;
    var out_dims = first.meta().shape;
    var sum_ax: i64 = 0;
    for (items) |a| {
        const b = mlx.logicalBoxFromArrPub(a) orelse return mlx.failOp("mlx_concatenate_axis", "null handle", &.{a});
        if (b.isEmpty() or b.meta().ndim != nd) return mlx.failOp("mlx_concatenate_axis", "empty array", &.{a});
        if (b.meta().dtype == .float64 and !mlx.isCpuStream(s)) return mlx.failErr("[concatenate] float64 is not supported on the GPU");
        for (0..nd) |d| {
            if (d != ax and b.meta().shape[d] != out_dims[d]) return mlx.failOp("mlx_concatenate_axis", "shape mismatch", &.{a});
        }
        sum_ax += b.meta().shape[ax];
    }
    out_dims[ax] = std.math.cast(i32, sum_ax) orelse return mlx.failOp("mlx_concatenate_axis", "integer overflow", &.{});

    const out_layout = contiguousLayout(out_dims[0..nd]) catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{});
    const out_elems = out_layout.elemCount();
    if (mlx.isCpuStream(s)) {
        const out = mlx.allocHostComplex64BoxPub(out_dims[0..nd]) catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{});
        var out_ok = false;
        defer if (!out_ok) out.release();
        if (out_elems == 0) {
            out_ok = true;
            mlx.assignLogicalResultPub(res, out);
            return 0;
        }
        const out_view = mlx.hostViewOf(out) catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{});
        var origin: [MAX_DIMS]i64 = @splat(0);
        var ax_off: i64 = 0;
        for (items) |a| {
            var casted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(casted);
            const cur_arr = if (mlx.mlx_array_dtype(a) == .complex64) a else blk: {
                if (mlx.mlx_astype(&casted, a, .complex64, s) != 0) return mlx.failOpInner("mlx_concatenate_axis", &.{a});
                break :blk casted;
            };
            const ib = mlx.logicalBoxFromArrPub(cur_arr) orelse return mlx.failOp("mlx_concatenate_axis", "null handle", &.{a});
            const in_elems = ib.meta().elemCount();
            if (in_elems > 0) {
                ib.ensureHostReadable() catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{a});
                origin[ax] = ax_off;
                mlx.copyIntoWindow(out_view, origin[0..nd], ib) catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{a});
            }
            ax_off += ib.meta().shape[ax];
        }
        out_ok = true;
        mlx.assignLogicalResultPub(res, out);
        return 0;
    }

    const out = mlx.allocGpuComplex64Box(out_dims[0..nd], true) catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{});
    var out_ok = false;
    defer if (!out_ok) out.release();
    if (out_elems == 0) {
        out_ok = true;
        mlx.assignLogicalResultPub(res, out);
        return 0;
    }
    const ax_stride = std.math.cast(usize, out_layout.strides[ax]) orelse return mlx.failOp("mlx_concatenate_axis", "invalid output stride", &.{});
    var ax_off: usize = 0;
    for (items) |a| {
        var casted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(casted);
        const cur_arr = if (mlx.mlx_array_dtype(a) == .complex64) a else blk: {
            if (mlx.mlx_astype(&casted, a, .complex64, s) != 0) return mlx.failOpInner("mlx_concatenate_axis", &.{a});
            break :blk casted;
        };
        const ib = mlx.logicalBoxFromArrPub(cur_arr) orelse return mlx.failOp("mlx_concatenate_axis", "null handle", &.{a});
        const in_elems = ib.meta().elemCount();
        if (in_elems > 0) {
            const off_elems = std.math.mul(usize, ax_off, ax_stride) catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{a});
            const off_bytes = std.math.mul(usize, off_elems, 8) catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{a});
            gpuCopyInplaceWithByteOffset(ib, out, off_bytes, .GeneralGeneral) catch |err_val| return mlx.failOpErr("mlx_concatenate_axis", err_val, &.{a});
        }
        ax_off += @intCast(ib.meta().shape[ax]);
    }
    out_ok = true;
    mlx.assignLogicalResultPub(res, out);
    return 0;
}

pub fn astypeComplex64(res: *mlx_array, src: *LogicalBox, dst_dt: mlx_dtype, s: mlx_stream) c_int {
    const sm = src.meta();
    if (sm.dtype == .float64 or dst_dt == .float64) {
        if (!mlx.isCpuStream(s)) return mlx.failErr("[astype] float64 is not supported on the GPU");
        return astypeComplex64Cpu(res, src, dst_dt);
    }
    if (mlx.isCpuStream(s)) return astypeComplex64Cpu(res, src, dst_dt);

    const src_gpu = if (sm.dtype == .complex64)
        (mlx.ensureGpuComplex64Box(src) catch |err_val| return mlx.failOpErr("astypeComplex64", err_val, &.{}))
    else blk: {
        src.retain();
        break :blk src;
    };
    defer src_gpu.release();

    const use_vec = sm.flags.contiguous and sm.data_size > 0;
    const out_layout = if (use_vec) src_gpu.layout() else (contiguousLayout(sm.shapeSlice()) catch |err_val| return mlx.failOpErr("astypeComplex64", err_val, &.{}));
    const out = allocLogicalGpuWithLayout(out_layout, dst_dt, true) catch |err_val| return mlx.failOpErr("astypeComplex64", err_val, &.{});
    errdefer out.release();
    if (out.meta().elemCount() > 0) {
        gpuCopyInplace(src_gpu, out, if (use_vec) .Vector else .General) catch {
            out.release();
            return mlx.failOp("astypeComplex64", "invalid argument", &.{});
        };
    }
    mlx.assignLogicalResultPub(res, out);
    return 0;
}

/// The element at `p` (dtype `dt`) as f32; a complex64 element gives its real part.
fn readRealAsF32(p: [*]const u8, dt: mlx_dtype) f32 {
    return switch (dt) {
        .bool_ => if (p[0] != 0) 1.0 else 0.0,
        .uint8 => @floatFromInt(p[0]),
        .int8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
        .uint16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
        .int16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
        .uint32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
        .int32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
        .uint64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
        .int64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
        .float16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little)))),
        .bfloat16 => ext.bf16ToF32(std.mem.readInt(u16, p[0..2], .little)),
        .float32 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
        .float64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, p[0..8], .little)))),
        .complex64 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
    };
}

fn writeRealFromF32(dst_ptr: [*]u8, idx: usize, dt: mlx_dtype, v: f32) void {
    switch (dt) {
        .bool_ => dst_ptr[idx] = if (v != 0.0) 1 else 0,
        .uint8 => dst_ptr[idx] = @truncate(@as(u64, @bitCast(@as(i64, @intFromFloat(v))))),
        .int8 => dst_ptr[idx] = @truncate(@as(u64, @bitCast(@as(i64, @intFromFloat(v))))),
        .uint16 => std.mem.writeInt(u16, dst_ptr[idx * 2 ..][0..2], @truncate(@as(u64, @bitCast(@as(i64, @intFromFloat(v))))), .little),
        .int16 => std.mem.writeInt(i16, dst_ptr[idx * 2 ..][0..2], @bitCast(@as(u16, @truncate(@as(u64, @bitCast(@as(i64, @intFromFloat(v))))))), .little),
        .uint32 => std.mem.writeInt(u32, dst_ptr[idx * 4 ..][0..4], @intFromFloat(v), .little),
        .int32 => std.mem.writeInt(i32, dst_ptr[idx * 4 ..][0..4], @intFromFloat(v), .little),
        .uint64 => std.mem.writeInt(u64, dst_ptr[idx * 8 ..][0..8], @intFromFloat(v), .little),
        .int64 => std.mem.writeInt(i64, dst_ptr[idx * 8 ..][0..8], @intFromFloat(v), .little),
        .float16 => std.mem.writeInt(u16, dst_ptr[idx * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
        .bfloat16 => std.mem.writeInt(u16, dst_ptr[idx * 2 ..][0..2], ext.types.f32ToBf16(v), .little),
        .float32 => std.mem.writeInt(u32, dst_ptr[idx * 4 ..][0..4], @bitCast(v), .little),
        .float64 => std.mem.writeInt(u64, dst_ptr[idx * 8 ..][0..8], @bitCast(@as(f64, @floatCast(v))), .little),
        .complex64 => {
            std.mem.writeInt(u32, dst_ptr[idx * 8 ..][0..4], @bitCast(v), .little);
            std.mem.writeInt(u32, dst_ptr[idx * 8 + 4 ..][0..4], 0, .little);
        },
    }
}

fn astypeComplex64Cpu(res: *mlx_array, src: *LogicalBox, dst_dt: mlx_dtype) c_int {
    src.ensureHostReadable() catch |err_val| return mlx.failOpErr("astypeComplex64Cpu", err_val, &.{});
    const sm = src.meta();
    const total = sm.elemCount();
    const shp = sm.shapeSlice();
    const src_view = mlx.hostViewOf(src) catch |err_val| return mlx.failOpErr("astypeComplex64Cpu", err_val, &.{});
    if (dst_dt == .complex64) {
        const out = mlx.allocGpuComplex64Box(shp, false) catch |err_val| return mlx.failOpErr("astypeComplex64Cpu", err_val, &.{});
        if (total > 0) {
            const dp: [*]Complex = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
            var it = src_view.iter();
            var i: usize = 0;
            while (it.next()) |p| : (i += 1) dp[i] = .{ .r = readRealAsF32(p, sm.dtype), .i = 0.0 };
        }
        mlx.assignLogicalResultPub(res, out);
        return 0;
    }
    if (dst_dt == .float64) {
        var c_dims: [MAX_DIMS]c_int = @splat(0);
        for (shp, 0..) |d, i| c_dims[i] = d;
        var out_arr = mlx.mlx_array_new();
        if (mlx.mlx_zeros(&out_arr, if (shp.len > 0) &c_dims else null, shp.len, .float64, mlx.mlx_default_cpu_stream_new()) != 0) return mlx.failOpInner("astypeComplex64Cpu", &.{});
        if (total > 0) {
            const ob = mlx.logicalBoxFromArrPub(out_arr).?;
            const dp = ob.hostPtrAfterEnsure().?;
            var it = src_view.iter();
            var i: usize = 0;
            while (it.next()) |p| : (i += 1) writeRealFromF32(dp, i, .float64, readRealAsF32(p, .complex64));
        }
        res.* = out_arr;
        return 0;
    }
    const out = allocLogicalGpuContiguous(shp, dst_dt, false) catch |err_val| return mlx.failOpErr("astypeComplex64Cpu", err_val, &.{});
    if (total > 0) {
        const dp = out.hostPtrAfterEnsure() orelse {
            out.release();
            return mlx.failOp("astypeComplex64Cpu", "invalid argument", &.{});
        };
        var it = src_view.iter();
        var i: usize = 0;
        while (it.next()) |p| : (i += 1) {
            if (dst_dt == .bool_) {
                const re: f32 = @bitCast(std.mem.readInt(u32, p[0..4], .little));
                const im: f32 = @bitCast(std.mem.readInt(u32, p[4..8], .little));
                dp[i] = if (re != 0.0 or im != 0.0) 1 else 0;
            } else {
                writeRealFromF32(dp, i, dst_dt, readRealAsF32(p, .complex64));
            }
        }
    }
    mlx.assignLogicalResultPub(res, out);
    return 0;
}

// -- Complex64 unary (`Conjugate`, `Real`, `Imag`) via `kg_ops_mlx_all_unary` -

pub const ComplexUnaryOp = enum {
    Abs,
    ArcCos,
    ArcSin,
    ArcTan,
    Conjugate,
    Cos,
    Cosh,
    Exp,
    Log,
    Log1p,
    Log2,
    Log10,
    Negative,
    Sign,
    Sin,
    Sinh,
    Square,
    Sqrt,
    Rsqrt,
    Tan,
    Tanh,
    Round,
    Real,
    Imag,
    fn keepsComplex(op: ComplexUnaryOp) bool {
        return op != .Real and op != .Imag;
    }

    fn toCpuOp(op: ComplexUnaryOp) linalg.CpuComplexUnaryOp {
        return switch (op) {
            .Abs => .Abs,
            .ArcCos => .ArcCos,
            .ArcSin => .ArcSin,
            .ArcTan => .ArcTan,
            .Conjugate => .Conjugate,
            .Cos => .Cos,
            .Cosh => .Cosh,
            .Exp => .Exp,
            .Log => .Log,
            .Log1p => .Log1p,
            .Log2 => .Log2,
            .Log10 => .Log10,
            .Negative => .Negative,
            .Sign => .Sign,
            .Sin => .Sin,
            .Sinh => .Sinh,
            .Square => .Square,
            .Sqrt => .Sqrt,
            .Rsqrt => .Rsqrt,
            .Tan => .Tan,
            .Tanh => .Tanh,
            .Round => .Round,
            .Real, .Imag => unreachable,
        };
    }
};

const UnaryComplexArg = enum { in, out };
const UnaryDims = struct { total: u64 };

fn unaryDimsFn(_: *const op_contract.Facts(UnaryComplexArg), d: UnaryDims) op_contract.Error!op_contract.Need(UnaryComplexArg, UnaryDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .in = 1, .out = 1 }) };
}

fn unaryComplexContract(comptime op: ComplexUnaryOp) op_contract.OpContract(UnaryComplexArg, StockRoute, UnaryDims, UnaryDims) {
    const out_dt: ext.DType = if (comptime op.keepsComplex()) .uint64 else .float32;
    const out_name: []const u8 = if (comptime op.keepsComplex()) "complex64" else "float32";
    const names: []const [:0]const u8 = if (comptime op.keepsComplex())
        &.{ "v_" ++ @tagName(op) ++ "complex64complex64", "v2_" ++ @tagName(op) ++ "complex64complex64", "gn1_" ++ @tagName(op) ++ "complex64complex64", "gn4large_" ++ @tagName(op) ++ "complex64complex64" }
    else
        &.{ "v_" ++ @tagName(op) ++ "complex64" ++ out_name, "vn_" ++ @tagName(op) ++ "complex64" ++ out_name, "v2_" ++ @tagName(op) ++ "complex64" ++ out_name, "gn1_" ++ @tagName(op) ++ "complex64" ++ out_name, "gn4large_" ++ @tagName(op) ++ "complex64" ++ out_name };
    return .{
        .args = .init(.{
            .in = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.uint64),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(out_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = names }),
        .dims = unaryDimsFn,
    };
}

fn gpuUnaryComplex64(src_in: *LogicalBox, comptime op: ComplexUnaryOp) ext.Error!*LogicalBox {
    const src = try mlx.ensureGpuComplex64Box(src_in);
    defer src.release();
    const sm = src.meta();
    const out_mlx: mlx_dtype = if (comptime op.keepsComplex()) .complex64 else .float32;
    const contiguous = sm.flags.contiguous and sm.data_size > 0;
    const out_layout = if (contiguous) src.layout() else try contiguousLayout(sm.shapeSlice());
    const out = try allocLogicalGpuWithLayout(out_layout, out_mlx, true);
    errdefer out.release();
    const total: u64 = if (contiguous) sm.data_size else sm.elemCount();
    if (total == 0) return out;

    var large = false;
    var wpt: u32 = 1;
    var grid: [3]u32 = .{ 1, 1, 1 };
    var ndim: u32 = 0;
    var shape_buf: [8]i32 = @splat(0);
    var strides_buf: [8]i64 = @splat(0);
    var prefix: []const u8 = undefined;

    if (contiguous) {
        large = total > std.math.maxInt(u32);
        wpt = 1; // get_work_per_thread(in.dtype()): 8 bytes per element
        prefix = if (large) "v2" else if (wpt > 1) "vn" else "v";
        if (large) {
            const g = stock_unary.computeUnaryV2Grid(sm.shapeSlice(), sm.stridesSlice(), wpt) orelse return ext.Error.InvalidShape;
            grid = .{ g[0], g[1], 1 };
        } else {
            grid[0] = @intCast((total + wpt - 1) / wpt);
        }
    } else {
        const c = stock_binary.collapse_contiguous_dims(sm.shapeSlice(), sm.stridesSlice(), sm.stridesSlice(), sm.stridesSlice(), std.math.maxInt(i32));
        large = sm.data_size > std.math.maxInt(i32) or total > std.math.maxInt(i32);
        wpt = if (large) 4 else 1;
        prefix = if (large) "gn4large" else "gn1";
        const nd = c.ndim;
        const dim0: u64 = if (nd > 0) @intCast(c.shape[nd - 1]) else 1;
        const dim1: u64 = if (nd > 1) @intCast(c.shape[nd - 2]) else 1;
        grid = .{
            @intCast((dim0 + wpt - 1) / wpt),
            @intCast(dim1),
            std.math.cast(u32, total / (dim0 * dim1)) orelse return ext.Error.InvalidShape,
        };
        const pad: usize = if (nd < 2) 2 - nd else 0;
        ndim = @intCast(nd + pad);
        @memset(shape_buf[0..pad], 1);
        @memcpy(shape_buf[pad..][0..nd], c.shape[0..nd]);
        @memcpy(strides_buf[pad..][0..nd], c.a_strides[0..nd]);
    }

    var fn_buf: [64]u8 = @splat(0);
    const out_name: []const u8 = if (comptime op.keepsComplex()) "complex64" else "float32";
    const fn_s = std.fmt.bufPrint(&fn_buf, "{s}_{s}complex64{s}", .{ prefix, @tagName(op), out_name }) catch return ext.Error.InvalidShape;
    fn_buf[fn_s.len] = 0;

    const sb = try src.asGpuComplexOrDevice();
    const db = try out.asGpuComplexOrDevice();
    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            in_t: ext.Tensor,
            out_t: ext.Tensor,
            fname_buf: [64]u8,
            fname_len: usize,
            is_contig: bool,
            is_large: bool,
            tot: u64,
            g: [3]u32,
            nd_u: u32,
            shp: [8]i32,
            str: [8]i64,
        ) ext.Error!void {
            const contract = comptime unaryComplexContract(op);
            const facts: op_contract.Facts(UnaryComplexArg) = .init(.{ .in = in_t.facts(), .out = out_t.facts() });
            const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = tot });
            const fname: [:0]const u8 = fname_buf[0..fname_len :0];
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                ctx.dev,
                .msl,
                metal_units.get(.kg_ops_mlx_all_unary).source,
                fname,
                .mlx_stock,
                &.none,
            );
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(in_t, 0);
            try enc.setTensor(out_t, 1);
            if (!is_contig) {
                try enc.setBytes(@ptrCast(&shp), nd_u * @sizeOf(i32), 2);
                try enc.setBytes(@ptrCast(&str), nd_u * @sizeOf(i64), 3);
                var nd_i: i32 = @intCast(nd_u);
                try enc.setValue(i32, &nd_i, 4);
                try enc.launchThreads(v.ticket(), g, stock_binary.get_block_dims_common(g[0], g[1], g[2], 10));
                return;
            }
            if (is_large) {
                var sz64: i64 = @intCast(tot);
                try enc.setValue(i64, &sz64, 2);
            } else {
                var sz32: u32 = @intCast(tot);
                try enc.setValue(u32, &sz32, 2);
            }
            try enc.launchThreads(v.ticket(), g, .{ @min(g[0], pso.max_tg_threads), 1, 1 });
        }
    };
    try mlx.encodeComplexOp(&.{sb}, &.{db}, Runner.run, .{
        try sb.gpuTensorAllowComplex64(),
        try db.gpuTensorAllowComplex64(),
        fn_buf,
        fn_s.len,
        contiguous,
        large,
        total,
        grid,
        ndim,
        shape_buf,
        strides_buf,
    });
    return out;
}

/// CPU-only complex64 unary op (e.g. `arcsinh`, `arccosh`, `arctanh`, which Stock MLX refuses on GPU).
pub fn unaryComplex64CpuOnly(res: *mlx_array, a: mlx_array, comptime op: linalg.CpuComplexUnaryOp, comptime op_name: []const u8, s: mlx_stream) c_int {
    if (!mlx.isCpuStream(s)) return mlx.failErr("[" ++ op_name ++ "] Does not support complex64 on GPU");
    const src = mlx.logicalBoxFromArrPub(a) orelse return mlx.failOp("unaryComplex64CpuOnly", "invalid argument", &.{a});
    if (src.isEmpty()) return mlx.failOp("unaryComplex64CpuOnly", "invalid argument", &.{a});
    src.ensureHostReadable() catch |err_val| return mlx.failOpErr("unaryComplex64CpuOnly", err_val, &.{a});
    const sm = src.meta();
    const total = sm.elemCount();
    const out = allocLogicalGpuContiguous(sm.shapeSlice(), .complex64, false) catch |err_val| return mlx.failOpErr("unaryComplex64CpuOnly", err_val, &.{a});
    if (total > 0) {
        const src_view = mlx.hostViewOf(src) catch |err_val| {
            out.release();
            return mlx.failOpErr("unaryComplex64CpuOnly", err_val, &.{a});
        };
        var it = src_view.iter();
        const dst_ptr = out.hostPtrAfterEnsure().?;
        var i: usize = 0;
        while (it.next()) |p| : (i += 1) {
            const z: linalg.C64 = .{
                .re = @bitCast(std.mem.readInt(u32, p[0..4], .little)),
                .im = @bitCast(std.mem.readInt(u32, p[4..8], .little)),
            };
            const y = linalg.evalComplexUnaryCpu(op, z);
            std.mem.writeInt(u32, dst_ptr[i * 8 ..][0..4], @bitCast(y.re), .little);
            std.mem.writeInt(u32, dst_ptr[i * 8 + 4 ..][0..4], @bitCast(y.im), .little);
        }
    }
    mlx.assignLogicalResultPub(res, out);
    return 0;
}

pub fn unaryComplex64(res: *mlx_array, a: mlx_array, comptime op: ComplexUnaryOp, s: mlx_stream) c_int {
    const src = mlx.logicalBoxFromArrPub(a) orelse return mlx.failOp("unaryComplex64", "invalid argument", &.{a});
    if (src.isEmpty()) return mlx.failOp("unaryComplex64", "invalid argument", &.{a});
    if (mlx.isCpuStream(s)) {
        src.ensureHostReadable() catch |err_val| return mlx.failOpErr("unaryComplex64", err_val, &.{a});
        const sm = src.meta();
        const total = sm.elemCount();
        const out_mlx: mlx_dtype = if (comptime op.keepsComplex()) .complex64 else .float32;
        const out = allocLogicalGpuContiguous(sm.shapeSlice(), out_mlx, false) catch |err_val| return mlx.failOpErr("unaryComplex64", err_val, &.{a});
        if (total > 0) {
            const src_view = mlx.hostViewOf(src) catch |err_val| {
                out.release();
                return mlx.failOpErr("unaryComplex64", err_val, &.{a});
            };
            var it = src_view.iter();
            if (comptime op.keepsComplex()) {
                const dp: [*]Complex = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
                var i: usize = 0;
                while (it.next()) |p| : (i += 1) {
                    const elem = @as(*const Complex, @ptrCast(@alignCast(p))).*;
                    const res_c = linalg.evalComplexUnaryCpu(comptime op.toCpuOp(), .{ .re = elem.r, .im = elem.i });
                    dp[i] = .{ .r = res_c.re, .i = res_c.im };
                }
            } else {
                const dp: [*]f32 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
                var i: usize = 0;
                while (it.next()) |p| : (i += 1) {
                    const elem = @as(*const Complex, @ptrCast(@alignCast(p))).*;
                    dp[i] = if (op == .Real) elem.r else elem.i;
                }
            }
        }
        mlx.assignLogicalResultPub(res, out);
        return 0;
    }
    const out = gpuUnaryComplex64(src, op) catch |err_val| return mlx.failOpErr("unaryComplex64", err_val, &.{a});
    mlx.assignLogicalResultPub(res, out);
    return 0;
}

// -- Complex64 binary ops via `kg_ops_mlx_all_binary` ------------------------

pub const ComplexBinaryOp = enum {
    Add,
    Subtract,
    Multiply,
    Divide,
    Maximum,
    Minimum,
    LogAddExp,
    Power,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    NaNEqual,
    pub fn returnsBool(op: ComplexBinaryOp) bool {
        return switch (op) {
            .Equal, .NotEqual, .Less, .LessEqual, .Greater, .GreaterEqual, .NaNEqual => true,
            else => false,
        };
    }
};

const BinaryComplexArg = enum { a, b, out };
const BinaryDims = struct { total: u32 };

fn binaryDimsFn(_: *const op_contract.Facts(BinaryComplexArg), d: BinaryDims) op_contract.Error!op_contract.Need(BinaryComplexArg, BinaryDims) {
    if (d.total == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .a = 1, .b = 1, .out = 1 }) };
}

fn comptimeBinaryComplexKernelNames(comptime op: ComplexBinaryOp) []const [:0]const u8 {
    comptime {
        const tag = @tagName(op);
        return &[_][:0]const u8{
            "ss_" ++ tag ++ "complex64",
            "sv_" ++ tag ++ "complex64",
            "vs_" ++ tag ++ "complex64",
            "vv_" ++ tag ++ "complex64",
            "g1_" ++ tag ++ "complex64",
            "g2_" ++ tag ++ "complex64",
            "g3_" ++ tag ++ "complex64",
            "gn2_" ++ tag ++ "complex64",
            "g1large_" ++ tag ++ "complex64",
            "g2large_" ++ tag ++ "complex64",
            "g3large_" ++ tag ++ "complex64",
            "gn4large_" ++ tag ++ "complex64",
        };
    }
}

fn binaryComplexContract(comptime op: ComplexBinaryOp) op_contract.OpContract(BinaryComplexArg, StockRoute, BinaryDims, BinaryDims) {
    const out_dt: ext.DType = if (comptime op.returnsBool()) .bool_ else .uint64;
    return .{
        .args = .init(.{
            .a = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.uint64),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .b = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.uint64),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(out_dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .strided }),
                .extent = .at_least,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = comptimeBinaryComplexKernelNames(op) }),
        .dims = binaryDimsFn,
    };
}

fn complexGt(a: Complex, b: Complex) bool {
    return (a.r > b.r) or (a.r == b.r and a.i > b.i);
}

fn complexGe(a: Complex, b: Complex) bool {
    return (a.r > b.r) or (a.r == b.r and a.i >= b.i);
}

fn complexDiv(a: Complex, b: Complex) Complex {
    const res = linalg.complexDiv(.{ .re = a.r, .im = a.i }, .{ .re = b.r, .im = b.i });
    return .{ .r = res.re, .i = res.im };
}

fn evalComplexBinaryCpu(comptime op: ComplexBinaryOp, va: Complex, vb: Complex) if (op.returnsBool()) bool else Complex {
    return switch (op) {
        .Add => .{ .r = va.r + vb.r, .i = va.i + vb.i },
        .Subtract => .{ .r = va.r - vb.r, .i = va.i - vb.i },
        .Multiply => blk: {
            const res = linalg.complexMul(.{ .re = va.r, .im = va.i }, .{ .re = vb.r, .im = vb.i });
            break :blk .{ .r = res.re, .i = res.im };
        },
        .Divide => complexDiv(va, vb),
        .Maximum => if (std.math.isNan(va.r) or std.math.isNan(va.i)) va else if (complexGt(va, vb)) va else vb,
        .Minimum => if (std.math.isNan(va.r) or std.math.isNan(va.i)) va else if (complexGt(vb, va)) va else vb,
        .LogAddExp => blk: {
            const res = linalg.complexLogAddExp(.{ .re = va.r, .im = va.i }, .{ .re = vb.r, .im = vb.i });
            break :blk .{ .r = res.re, .i = res.im };
        },
        .Power => blk: {
            if (va.r == 0 and va.i == 0) {
                if (std.math.isNan(vb.r) or std.math.isNan(vb.i)) {
                    const qnan = std.math.nan(f32);
                    break :blk .{ .r = qnan, .i = qnan };
                }
                if (vb.r == 0 and vb.i == 0) break :blk .{ .r = 1, .i = 0 };
                if (vb.r > 0 and vb.i == 0) break :blk .{ .r = 0, .i = 0 };
                const qnan = std.math.nan(f32);
                break :blk .{ .r = qnan, .i = qnan };
            }
            const r = host_libm.hypotF32(va.r, va.i);
            const theta = host_libm.atan2F32(va.i, va.r);
            const lr = host_libm.logF32(r);
            const mag = host_libm.expF32(vb.r * lr - vb.i * theta);
            const ang = vb.r * theta + vb.i * lr;
            const sc = host_libm.sincosF32(ang);
            break :blk .{ .r = mag * sc.c, .i = mag * sc.s };
        },
        .Equal => va.r == vb.r and va.i == vb.i,
        .NotEqual => va.r != vb.r or va.i != vb.i,
        .Greater => complexGt(va, vb),
        .GreaterEqual => complexGe(va, vb),
        .Less => complexGt(vb, va),
        .LessEqual => complexGe(vb, va),
        .NaNEqual => (va.r == vb.r and va.i == vb.i) or
            (std.math.isNan(va.r) and std.math.isNan(vb.r) and std.math.isNan(va.i) and std.math.isNan(vb.i)) or
            (va.r == vb.r and std.math.isNan(va.i) and std.math.isNan(vb.i)) or
            (std.math.isNan(va.r) and std.math.isNan(vb.r) and va.i == vb.i),
    };
}

fn computeBroadcast2(a: TensorLayout, b: TensorLayout) ext.Error!struct {
    ndim: usize,
    shape: [MAX_DIMS]i32,
    a_strides: [MAX_DIMS]i64,
    b_strides: [MAX_DIMS]i64,
} {
    const out_nd = @max(a.ndim, b.ndim);
    if (out_nd > MAX_DIMS) return ext.Error.InvalidShape;
    var shape: [MAX_DIMS]i32 = @splat(0);
    var astr: [MAX_DIMS]i64 = @splat(0);
    var bstr: [MAX_DIMS]i64 = @splat(0);
    for (0..out_nd) |i| {
        const ai = if (i + a.ndim >= out_nd) i + a.ndim - out_nd else null;
        const bi = if (i + b.ndim >= out_nd) i + b.ndim - out_nd else null;
        const ad: i32 = if (ai) |idx| a.shape[idx] else 1;
        const bd: i32 = if (bi) |idx| b.shape[idx] else 1;
        if (ad != bd and ad != 1 and bd != 1) return ext.Error.InvalidShape;
        shape[i] = @max(ad, bd);
        astr[i] = if (ai) |idx| (if (ad == 1 and shape[i] > 1) 0 else a.strides[idx]) else 0;
        bstr[i] = if (bi) |idx| (if (bd == 1 and shape[i] > 1) 0 else b.strides[idx]) else 0;
    }
    return .{ .ndim = out_nd, .shape = shape, .a_strides = astr, .b_strides = bstr };
}

fn gpuMultiplyComplex64Inplace(a_in: *LogicalBox, b_in: *LogicalBox, out_opt: ?*LogicalBox) ext.Error!*LogicalBox {
    return gpuBinaryComplex64Inplace(.Multiply, a_in, b_in, out_opt);
}

fn gpuBinaryComplex64Inplace(comptime op: ComplexBinaryOp, a_in: *LogicalBox, b_in: *LogicalBox, out_opt: ?*LogicalBox) ext.Error!*LogicalBox {
    const a = try mlx.ensureGpuComplex64Box(a_in);
    defer a.release();
    const b = try mlx.ensureGpuComplex64Box(b_in);
    defer b.release();

    const bc = try computeBroadcast2(a.layout(), b.layout());
    const out_shape = bc.shape[0..bc.ndim];
    var bc_elems: usize = 1;
    for (out_shape) |d| bc_elems *= @intCast(d);
    const a_expanded = bc_elems > a.meta().elemCount();
    const b_expanded = bc_elems > b.meta().elemCount();
    const a_lay = stock_binary.ArrayLayout{
        .data_size = a.meta().data_size,
        .contiguous = a.meta().flags.contiguous,
        .row_contiguous = a.meta().flags.row_contiguous and !a_expanded,
        .col_contiguous = a.meta().flags.col_contiguous and !a_expanded,
    };
    const b_lay = stock_binary.ArrayLayout{
        .data_size = b.meta().data_size,
        .contiguous = b.meta().flags.contiguous,
        .row_contiguous = b.meta().flags.row_contiguous and !b_expanded,
        .col_contiguous = b.meta().flags.col_contiguous and !b_expanded,
    };
    const bopt = stock_binary.get_binary_op_type(a_lay, b_lay);

    const out_layout: TensorLayout = switch (bopt) {
        .ScalarScalar, .VectorScalar, .VectorVector => blk: {
            var l = a.layout();
            l.ndim = @intCast(bc.ndim);
            l.shape = bc.shape;
            l.strides = bc.a_strides;
            break :blk l;
        },
        .ScalarVector => blk: {
            var l = b.layout();
            l.ndim = @intCast(bc.ndim);
            l.shape = bc.shape;
            l.strides = bc.b_strides;
            break :blk l;
        },
        .General => try contiguousLayout(out_shape),
    };

    const out_mlx: mlx_dtype = if (comptime op.returnsBool()) .bool_ else .complex64;
    const out = if (out_opt) |existing| blk: {
        existing.setOutputLayout(out_layout);
        existing.retain();
        break :blk existing;
    } else try allocLogicalGpuWithLayout(out_layout, out_mlx, true);
    errdefer out.release();

    const out_elems = out_layout.elemCount();
    const total: u32 = switch (bopt) {
        .ScalarScalar, .VectorScalar, .VectorVector => std.math.cast(u32, a_lay.data_size) orelse return ext.Error.InvalidShape,
        .ScalarVector => std.math.cast(u32, b_lay.data_size) orelse return ext.Error.InvalidShape,
        .General => std.math.cast(u32, out_elems) orelse return ext.Error.InvalidShape,
    };
    if (total == 0 or out_elems == 0) return out;

    var collapsed: stock_binary.CollapsedBinary = .{};
    var large = false;
    var wpt: u32 = 1;
    var pfx: []const u8 = undefined;

    if (bopt == .General) {
        var out_strides: [8]i64 = @splat(0);
        if (bc.ndim > 0) {
            var st: i64 = 1;
            var d = bc.ndim;
            while (d > 0) {
                d -= 1;
                out_strides[d] = st;
                st *= bc.shape[d];
            }
        }
        collapsed = stock_binary.collapse_contiguous_dims(
            out_shape,
            bc.a_strides[0..bc.ndim],
            bc.b_strides[0..bc.ndim],
            out_strides[0..bc.ndim],
            std.math.maxInt(i32),
        );
        var max_a: i128 = 0;
        var max_b: i128 = 0;
        for (0..collapsed.ndim) |i| {
            const span: i128 = @as(i128, @max(collapsed.shape[i] - 1, 0));
            max_a += span * @as(i128, @intCast(@abs(collapsed.a_strides[i])));
            max_b += span * @as(i128, @intCast(@abs(collapsed.b_strides[i])));
        }
        large = (total > std.math.maxInt(i32)) or (max_a > std.math.maxInt(i32)) or (max_b > std.math.maxInt(i32));
        wpt = if (large) 4 else 2;
        pfx = switch (collapsed.ndim) {
            1 => if (large) "g1large" else "g1",
            2 => if (large) "g2large" else "g2",
            3 => if (large) "g3large" else "g3",
            else => if (large) "gn4large" else "gn2",
        };
    } else {
        pfx = switch (bopt) {
            .ScalarScalar => "ss",
            .ScalarVector => "sv",
            .VectorScalar => "vs",
            .VectorVector => "vv",
            .General => unreachable,
        };
    }

    var fn_buf: [64]u8 = @splat(0);
    const fn_s = std.fmt.bufPrint(&fn_buf, "{s}_{s}complex64", .{ pfx, @tagName(op) }) catch return ext.Error.InvalidShape;
    fn_buf[fn_s.len] = 0;

    const ab = try a.asGpuComplexOrDevice();
    const bb = try b.asGpuComplexOrDevice();
    const ob = try out.asGpuComplexOrDevice();

    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            at: ext.Tensor,
            bt: ext.Tensor,
            ot: ext.Tensor,
            fname_buf: [64]u8,
            fname_len: usize,
            bo: stock_binary.BinaryOpType,
            tot: u32,
            w: u32,
            col: stock_binary.CollapsedBinary,
        ) ext.Error!void {
            const contract = comptime binaryComplexContract(op);
            const facts: op_contract.Facts(BinaryComplexArg) = .init(.{
                .a = at.facts(),
                .b = bt.facts(),
                .out = ot.facts(),
            });
            const v = try op_contract.validate(&contract, .stock, &facts, .{ .total = tot });
            const fname: [:0]const u8 = fname_buf[0..fname_len :0];
            const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                ctx.dev,
                .msl,
                metal_units.get(.kg_ops_mlx_all_binary).source,
                fname,
                .mlx_stock,
                &.none,
            );
            try enc.bindPipeline(v.ticket(), pso);
            try enc.setTensorReadOnly(at, 0);
            try enc.setTensorReadOnly(bt, 1);
            try enc.setTensor(ot, 2);
            if (bo == .General) {
                const nd = col.ndim;
                var dim0: u32 = if (nd > 0) @intCast(col.shape[nd - 1]) else 1;
                const dim1: u32 = if (nd > 1) @intCast(col.shape[nd - 2]) else 1;
                const rest: u32 = tot / (dim0 * dim1);
                if (nd > 3) {
                    var shp = col.shape;
                    var astr = col.a_strides;
                    var bstr = col.b_strides;
                    var nd_i: i32 = @intCast(nd);
                    try enc.setValue([8]i32, &shp, 3);
                    try enc.setValue([8]i64, &astr, 4);
                    try enc.setValue([8]i64, &bstr, 5);
                    try enc.setValue(i32, &nd_i, 6);
                    dim0 = (dim0 + w - 1) / w;
                } else if (nd == 1) {
                    var as0 = col.a_strides[0];
                    var bs0 = col.b_strides[0];
                    try enc.setValue(i64, &as0, 3);
                    try enc.setValue(i64, &bs0, 4);
                } else if (nd == 2) {
                    var astr: [2]i64 = .{ col.a_strides[0], col.a_strides[1] };
                    var bstr: [2]i64 = .{ col.b_strides[0], col.b_strides[1] };
                    try enc.setValue([2]i64, &astr, 3);
                    try enc.setValue([2]i64, &bstr, 4);
                } else {
                    var astr: [3]i64 = .{ col.a_strides[0], col.a_strides[1], col.a_strides[2] };
                    var bstr: [3]i64 = .{ col.b_strides[0], col.b_strides[1], col.b_strides[2] };
                    try enc.setValue([3]i64, &astr, 3);
                    try enc.setValue([3]i64, &bstr, 4);
                }
                const tg = stock_binary.get_block_dims_common(dim0, dim1, rest, 10);
                try enc.launchThreads(v.ticket(), .{ dim0, dim1, rest }, .{ tg[0], tg[1], tg[2] });
            } else if (bo == .ScalarScalar) {
                try enc.launchThreads(v.ticket(), .{ tot, 1, 1 }, .{ @min(tot, pso.max_tg_threads), 1, 1 });
            } else {
                var sz: u32 = tot;
                try enc.setValue(u32, &sz, 3);
                try enc.launchThreads(v.ticket(), .{ tot, 1, 1 }, .{ @min(tot, pso.max_tg_threads), 1, 1 });
            }
        }
    };
    try mlx.encodeComplexOp(&.{ ab, bb }, &.{ob}, Runner.run, .{
        try ab.gpuTensorAllowComplex64(),
        try bb.gpuTensorAllowComplex64(),
        try ob.gpuTensorAllowComplex64(),
        fn_buf,
        fn_s.len,
        bopt,
        total,
        wpt,
        collapsed,
    });
    return out;
}

pub fn binaryComplex64(comptime op: ComplexBinaryOp, res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    var ac = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ac);
    var bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bc);

    if (mlx.mlx_array_dtype(a) == .complex64) {
        if (mlx.mlx_array_set(&ac, a) != 0) return mlx.failOpInner("binaryComplex64", &.{ a, b });
    } else {
        if (mlx.mlx_astype(&ac, a, .complex64, s) != 0) return mlx.failOpInner("binaryComplex64", &.{ a, b });
    }
    if (mlx.mlx_array_dtype(b) == .complex64) {
        if (mlx.mlx_array_set(&bc, b) != 0) return mlx.failOpInner("binaryComplex64", &.{ a, b });
    } else {
        if (mlx.mlx_astype(&bc, b, .complex64, s) != 0) return mlx.failOpInner("binaryComplex64", &.{ a, b });
    }

    const ab = mlx.logicalBoxFromArrPub(ac) orelse return mlx.failOp("binaryComplex64", "invalid argument", &.{ a, b });
    const bb = mlx.logicalBoxFromArrPub(bc) orelse return mlx.failOp("binaryComplex64", "invalid argument", &.{ a, b });
    if (mlx.isCpuStream(s)) {
        ab.ensureHostReadable() catch |err_val| return mlx.failOpErr("binaryComplex64", err_val, &.{ a, b });
        bb.ensureHostReadable() catch |err_val| return mlx.failOpErr("binaryComplex64", err_val, &.{ a, b });
        const bcast = computeBroadcast2(ab.layout(), bb.layout()) catch |err_val| return mlx.failOpErr("binaryComplex64", err_val, &.{ a, b });
        const out_mlx: mlx_dtype = if (comptime op.returnsBool()) .bool_ else .complex64;
        const out = allocLogicalGpuContiguous(bcast.shape[0..bcast.ndim], out_mlx, false) catch |err_val| return mlx.failOpErr("binaryComplex64", err_val, &.{ a, b });
        const total = out.meta().elemCount();
        if (total > 0) {
            // Both inputs as strided views over their broadcast layouts (#1457).
            const shp = bcast.shape[0..bcast.ndim];
            const av = mlx.hostViewWithLayout(ab, shp, bcast.a_strides[0..bcast.ndim]) catch |err_val| {
                out.release();
                return mlx.failOpErr("binaryComplex64", err_val, &.{ a, b });
            };
            const bv = mlx.hostViewWithLayout(bb, shp, bcast.b_strides[0..bcast.ndim]) catch |err_val| {
                out.release();
                return mlx.failOpErr("binaryComplex64", err_val, &.{ a, b });
            };
            const R = if (comptime op.returnsBool()) bool else Complex;
            const dp: [*]R = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
            for (0..total) |i| dp[i] = evalComplexBinaryCpu(op, av.get(Complex, i), bv.get(Complex, i));
        }
        mlx.assignLogicalResultPub(res, out);
        return 0;
    }

    const out = gpuBinaryComplex64Inplace(op, ab, bb, null) catch |err_val| return mlx.failOpErr("binaryComplex64", err_val, &.{ a, b });
    mlx.assignLogicalResultPub(res, out);
    return 0;
}

pub fn multiplyComplex64(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) c_int {
    return binaryComplex64(.Multiply, res, a, b, s);
}

// ── CPU precomputation of Rader & Bluestein constants ───────────────────────

fn computeRadersConstants(rader_n: i32) ext.Error!struct { b_q: *LogicalBox, g_q: *LogicalBox, g_minus_q: *LogicalBox } {
    @setFloatMode(.strict);
    const len: usize = @intCast(rader_n - 1);
    const proot = primitiveRoot(rader_n);
    const inv = modExp(proot, rader_n - 2, rader_n);

    const g_q = try allocLogicalGpuContiguous(&.{rader_n - 1}, .int16, false);
    errdefer g_q.release();
    const g_minus_q = try allocLogicalGpuContiguous(&.{rader_n - 1}, .int16, false);
    errdefer g_minus_q.release();
    const b_q_fft = try mlx.allocGpuComplex64Box(&.{rader_n - 1}, false);
    errdefer b_q_fft.release();

    const g_q_ptr: [*]i16 = @ptrCast(@alignCast(g_q.hostPtrAfterEnsure().?));
    const g_mq_ptr: [*]i16 = @ptrCast(@alignCast(g_minus_q.hostPtrAfterEnsure().?));
    const b_q_ptr: [*]Complex = @ptrCast(@alignCast(b_q_fft.hostPtrAfterEnsure().?));

    const rader_n_f64: f64 = @floatFromInt(rader_n);
    for (0..len) |i| {
        const ii: i32 = @intCast(i);
        g_q_ptr[i] = @intCast(modExp(proot, ii, rader_n));
        g_mq_ptr[i] = @intCast(modExp(inv, ii, rader_n));
        // Exact precision match with `mlx/backend/metal/fft.cpp:274-275`:
        // `float pi_i = (float)g_minus_q[i] * -2.0 * M_PI / rader_n;`
        // `b_q[i] = std::exp(std::complex<float>(0, pi_i));`
        const g_f32: f32 = @floatFromInt(g_mq_ptr[i]);
        const pi_i: f32 = @floatCast((@as(f64, @floatCast(g_f32)) * -2.0 * std.math.pi) / rader_n_f64);
        const sc_r = host_libm.sincosF32(pi_i);
        b_q_ptr[i] = .{ .r = sc_r.c, .i = sc_r.s };
    }

    pocketfft.c2c1dInplace(std.heap.c_allocator, b_q_ptr[0..len], 1.0, true) catch return ext.Error.OutOfMemory;
    return .{ .b_q = b_q_fft, .g_q = g_q, .g_minus_q = g_minus_q };
}

fn computeBluesteinConstants(n: i32, bluestein_n: i32, radix_twiddle_size: i32) ext.Error!struct { w_k: *LogicalBox, w_q: *LogicalBox } {
    @setFloatMode(.strict);
    const nu: usize = @intCast(n);
    const bu: usize = @intCast(bluestein_n);
    const total_wq: i32 = bluestein_n + radix_twiddle_size;

    const w_k = try mlx.allocGpuComplex64Box(&.{n}, false);
    errdefer w_k.release();
    const w_q = try mlx.allocGpuComplex64Box(&.{total_wq}, false);
    errdefer w_q.release();

    const w_k_ptr: [*]Complex = @ptrCast(@alignCast(w_k.hostPtrAfterEnsure().?));
    const w_q_ptr: [*]Complex = @ptrCast(@alignCast(w_q.hostPtrAfterEnsure().?));
    @memset(w_q_ptr[0..@intCast(total_wq)], .{ .r = 0.0, .i = 0.0 });

    const n_f64: f64 = @floatFromInt(n);
    var i: i32 = -n + 1;
    while (i < n) : (i += 1) {
        const i_f64: f64 = @floatFromInt(i);
        const theta: f64 = (i_f64 * i_f64 * std.math.pi) / n_f64;
        const idx: usize = @intCast(i + n - 1);
        w_q_ptr[idx] = .{ .r = @floatCast(host_libm.cosF64(theta)), .i = @floatCast(host_libm.sinF64(theta)) };
        if (i >= 0) {
            const neg_theta: f64 = -theta;
            w_k_ptr[@intCast(i)] = .{ .r = @floatCast(host_libm.cosF64(neg_theta)), .i = @floatCast(host_libm.sinF64(neg_theta)) };
        }
    }
    _ = nu;

    pocketfft.c2c1dInplace(std.heap.c_allocator, w_q_ptr[0..bu], 1.0, true) catch return ext.Error.OutOfMemory;
    return .{ .w_k = w_k, .w_q = w_q };
}

// ── OpContract for `kg_ops_mlx_fft` (`qs_mlx_fft.metal`) ────────────────────

const FftArg = enum { in, out, aux0, aux1, aux2 };
const FftDims = struct { n_transforms: u64 };

fn fftDimsFn(_: *const op_contract.Facts(FftArg), d: FftDims) op_contract.Error!op_contract.Need(FftArg, FftDims) {
    if (d.n_transforms == 0) return op_contract.Error.InvalidShape;
    return .{ .dims = d, .elems = .init(.{ .in = 1, .out = 1, .aux0 = 1, .aux1 = 1, .aux2 = 1 }) };
}

const FFT_KERNEL_NAMES = blk: {
    @setEvalBranchQuota(100_000);
    const tgs = [_][]const u8{ "256", "512", "1024", "2048", "4096" };
    const io_pairs = [_][2][]const u8{
        .{ "float2", "float2" },
        .{ "float", "float2" },
        .{ "float2", "float" },
    };
    var list: []const [:0]const u8 = &.{"generate_bluestein_twiddles"};
    for (tgs) |tg| {
        for (io_pairs) |io| {
            list = list ++ &[_][:0]const u8{
                "fft_mem_" ++ tg ++ "_" ++ io[0] ++ "_" ++ io[1],
                "rader_fft_mem_" ++ tg ++ "_" ++ io[0] ++ "_" ++ io[1],
                "bluestein_fft_mem_" ++ tg ++ "_" ++ io[0] ++ "_" ++ io[1],
            };
        }
        list = list ++ &[_][:0]const u8{
            "four_step_mem_" ++ tg ++ "_float2_float2_0_false",
            "four_step_mem_" ++ tg ++ "_float2_float2_1_false",
            "four_step_mem_" ++ tg ++ "_float_float2_0_true",
            "four_step_mem_" ++ tg ++ "_float2_float2_1_true",
            "four_step_mem_" ++ tg ++ "_float2_float2_0_true",
            "four_step_mem_" ++ tg ++ "_float2_float_1_true",
        };
    }
    break :blk list;
};

const FFT_DT_SET = op_contract.DTypeSet.fromSlice(&.{ .float32, .uint64 });
const FFT_AUX_DT_SET = op_contract.DTypeSet.fromSlice(&.{ .uint64, .int16 });

pub const FFT_CONTRACT: op_contract.OpContract(FftArg, StockRoute, FftDims, FftDims) = .{
    .args = .init(.{
        .in = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = FFT_DT_SET,
            .dtype_as = null,
            .layout = .init(.{ .stock = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .out = .{
            .role = .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.any,
            .dtypes = FFT_DT_SET,
            .dtype_as = null,
            .layout = .init(.{ .stock = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .aux0 = .{
            .role = .buffer_rw,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = FFT_AUX_DT_SET,
            .dtype_as = null,
            .layout = .init(.{ .stock = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .aux1 = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = FFT_AUX_DT_SET,
            .dtype_as = null,
            .layout = .init(.{ .stock = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
        .aux2 = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.any,
            .dtypes = FFT_AUX_DT_SET,
            .dtype_as = null,
            .layout = .init(.{ .stock = .strided }),
            .extent = .at_least,
            .in_place_with = null,
        },
    }),
    .kernels = .init(.{ .stock = FFT_KERNEL_NAMES }),
    .dims = fftDimsFn,
};

// ── GPU FFT execution (`mlx/backend/metal/fft.cpp:348-1032`) ────────────────

fn isContiguousFft(box: *const LogicalBox, axis: usize) bool {
    const m = box.meta();
    return m.strides[axis] == 1 and (m.flags.row_contiguous or m.flags.col_contiguous);
}

fn strideOrder(box: *const LogicalBox, out_order: *[MAX_DIMS]usize) usize {
    const m = box.meta();
    const nd: usize = m.ndim;
    for (0..nd) |i| out_order[i] = i;
    // Insertion sort (stable!) descending by |strides[l]| > |strides[r]|.
    for (1..nd) |i| {
        const key = out_order[i];
        const key_abs = @abs(m.strides[key]);
        var j = i;
        while (j > 0 and key_abs > @abs(m.strides[out_order[j - 1]])) : (j -= 1) {
            out_order[j] = out_order[j - 1];
        }
        out_order[j] = key;
    }
    return nd;
}

fn axisDenseStrides(shape: []const i32, order: []const usize, axis: usize) [MAX_DIMS]i64 {
    var strides: [MAX_DIMS]i64 = @splat(0);
    strides[axis] = 1;
    var stride: i64 = shape[axis];
    var i: usize = shape.len;
    while (i > 0) {
        i -= 1;
        if (order[i] != axis) {
            strides[order[i]] = stride;
            stride *= shape[order[i]];
        }
    }
    return strides;
}

fn makeBroadcastView1D(vec1d: *LogicalBox, target_shape: []const i32, axis: usize) ext.Error!*LogicalBox {
    var strides: [MAX_DIMS]i64 = @splat(0);
    strides[axis] = 1;
    var shp: [MAX_DIMS]i32 = @splat(0);
    @memcpy(shp[0..target_shape.len], target_shape);
    const l: TensorLayout = .{
        .ndim = @intCast(target_shape.len),
        .shape = shp,
        .strides = strides,
        .data_size = vec1d.meta().data_size,
        .flags = .{ .contiguous = false, .row_contiguous = false, .col_contiguous = false },
    };
    return mlx.makeComplexOrLogicalViewWithOffset(vec1d, l, vec1d.meta().dtype, 0);
}

/// Stock `slice_gpu` (`mlx/backend/common/slicing.cpp:7-69`, `mlx/backend/gpu/slicing.cpp:9-16`):
/// zero-copy view with exact MLX `data_size` and contiguity flags (no copy kernel).
fn sliceGpuView(src: *LogicalBox, starts: []const i32, slice_shape: []const i32, slice_strides: []const i32) ext.Error!*LogicalBox {
    const sm = src.meta();
    const nd: usize = sm.ndim;
    var out_elems: usize = 1;
    for (slice_shape[0..nd]) |dim| {
        if (dim < 0) return ext.Error.InvalidShape;
        out_elems = std.math.mul(usize, out_elems, @intCast(dim)) catch return ext.Error.InvalidShape;
    }
    if (out_elems == 0) {
        return allocLogicalGpuContiguous(slice_shape[0..nd], sm.dtype, true);
    }

    var out_strides: [MAX_DIMS]i64 = @splat(0);
    var elem_off: i64 = 0;
    var low_idx: i64 = 0;
    var high_idx: i64 = 0;
    for (0..nd) |d| {
        out_strides[d] = sm.strides[d] * @as(i64, slice_strides[d]);
        elem_off += @as(i64, starts[d]) * sm.strides[d];
        const delta = out_strides[d] * @as(i64, slice_shape[d] - 1);
        if (out_strides[d] > 0) {
            high_idx += delta;
        } else {
            low_idx += delta;
        }
    }
    const data_size_i64 = (high_idx - low_idx) + 1;
    if (data_size_i64 < 0) return ext.Error.InvalidShape;
    const data_size: usize = @intCast(data_size_i64);
    const byte_delta = std.math.cast(isize, @as(i128, elem_off) * @as(i128, sm.byteSize())) orelse
        return ext.Error.InvalidShape;

    var shp: [MAX_DIMS]i32 = @splat(0);
    @memcpy(shp[0..nd], slice_shape[0..nd]);
    const chk = mlx.checkContiguityLayout(slice_shape[0..nd], out_strides[0..nd]);
    const view_layout: TensorLayout = .{
        .ndim = @intCast(nd),
        .shape = shp,
        .strides = out_strides,
        .data_size = data_size,
        .flags = .{
            .contiguous = chk.row_contiguous or chk.col_contiguous or (sm.flags.contiguous and chk.no_broadcast_data_size == data_size),
            .row_contiguous = chk.row_contiguous,
            .col_contiguous = chk.col_contiguous,
        },
    };
    return mlx.makeComplexOrLogicalViewWithOffset(src, view_layout, sm.dtype, byte_delta);
}

/// Stock `multi_upload_bluestein_fft` (`mlx/backend/metal/fft.cpp:348-496`).
fn multiUploadBluesteinFft(
    in_box: *LogicalBox,
    out_shape: []const i32,
    out_dtype: mlx_dtype,
    axis: usize,
    inverse: bool,
    real: bool,
    plan: FFTPlan,
) ext.Error!*LogicalBox {
    const im = in_box.meta();
    const nd: usize = im.ndim;
    const n: i32 = if (inverse) out_shape[axis] else im.shape[axis];

    const bc = try computeBluesteinConstants(n, plan.bluestein_n, 0);
    defer bc.w_k.release();
    defer bc.w_q.release();

    const temp_shape = if (inverse) out_shape else im.shapeSlice();
    const temp: *LogicalBox = if (real and !inverse) blk: {
        const t = try mlx.allocGpuComplex64Box(temp_shape, true);
        errdefer t.release();
        try gpuCopyInplace(in_box, t, .General);
        break :blk t;
    } else if (real and inverse) blk: {
        const in_gpu = try mlx.ensureGpuComplex64Box(in_box);
        defer in_gpu.release();
        const back_offset: i32 = if (@rem(n, 2) == 0) 2 else 1;
        var slice_shape: [MAX_DIMS]i32 = @splat(0);
        @memcpy(slice_shape[0..nd], in_gpu.meta().shapeSlice());
        slice_shape[axis] -= back_offset;

        const conj_temp = try gpuUnaryComplex64(in_gpu, .Conjugate);
        defer conj_temp.release();

        var rstarts: [MAX_DIMS]i32 = @splat(0);
        var rstrides: [MAX_DIMS]i32 = @splat(1);
        rstarts[axis] = in_gpu.meta().shape[axis] - back_offset;
        rstrides[axis] = -1;
        const slice_temp = try sliceGpuView(in_gpu, rstarts[0..nd], slice_shape[0..nd], rstrides[0..nd]);
        defer slice_temp.release();

        // Concatenate {conj_temp, slice_temp} along `axis`.
        const t = try mlx.allocGpuComplex64Box(temp_shape, true);
        errdefer t.release();
        try gpuCopyInplaceWithByteOffset(conj_temp, t, 0, .GeneralGeneral);
        if (slice_temp.meta().elemCount() > 0) {
            const t_stride = std.math.cast(usize, t.meta().strides[axis]) orelse return ext.Error.InvalidShape;
            const off_elems: usize = std.math.mul(usize, @intCast(conj_temp.meta().shape[axis]), t_stride) catch return ext.Error.InvalidShape;
            try gpuCopyInplaceWithByteOffset(slice_temp, t, off_elems * 8, .GeneralGeneral);
        }
        break :blk t;
    } else if (inverse) blk: {
        break :blk try gpuUnaryComplex64(in_box, .Conjugate);
    } else blk: {
        in_box.retain();
        break :blk in_box;
    };
    defer temp.release();

    const w_k_bcast = try makeBroadcastView1D(bc.w_k, temp_shape, axis);
    defer w_k_bcast.release();
    const temp1 = try gpuMultiplyComplex64Inplace(temp, w_k_bcast, null);
    defer temp1.release();

    // Zero-pad temp1 along `axis` to `plan.bluestein_n`.
    var padded_shape: [MAX_DIMS]i32 = @splat(0);
    @memcpy(padded_shape[0..nd], out_shape[0..nd]);
    padded_shape[axis] = plan.bluestein_n;
    const pad_temp = try allocZeroComplex64Gpu(padded_shape[0..nd]);
    defer pad_temp.release();
    try gpuCopyInplaceWithByteOffset(temp1, pad_temp, 0, .GeneralGeneral);

    // Forward FFT on `plan.bluestein_n` (power of 2).
    const pad_temp1 = try fftOpAlloc(pad_temp, padded_shape[0..nd], .complex64, axis, false, false, .{}, null);
    defer pad_temp1.release();

    // Multiply by w_q (reusing pad_temp buffer).
    const w_q_bcast = try makeBroadcastView1D(bc.w_q, padded_shape[0..nd], axis);
    defer w_q_bcast.release();
    const pad_mul = try gpuMultiplyComplex64Inplace(pad_temp1, w_q_bcast, pad_temp);
    defer pad_mul.release();

    // Inverse FFT on `plan.bluestein_n` (reusing pad_temp1 buffer).
    const pad_ifft = try fftOpAlloc(pad_mul, padded_shape[0..nd], .complex64, axis, true, false, .{}, pad_temp1);
    defer pad_ifft.release();

    // Slice central n elements: starts[axis] = plan.bluestein_n - (plan.bluestein_n - (2*n - 1)) - n = n - 1.
    const offset = plan.bluestein_n - (2 * n - 1);
    var starts: [MAX_DIMS]i32 = @splat(0);
    const strides_one: [MAX_DIMS]i32 = @splat(1);
    starts[axis] = plan.bluestein_n - offset - n;
    const temp2 = try sliceGpuView(pad_ifft, starts[0..nd], temp_shape, strides_one[0..nd]);
    defer temp2.release();

    const temp1_out = try gpuMultiplyComplex64Inplace(temp2, w_k_bcast, temp1);
    defer temp1_out.release();

    if (real and !inverse) {
        const rstarts: [MAX_DIMS]i32 = @splat(0);
        return sliceGpuView(temp1_out, rstarts[0..nd], out_shape, strides_one[0..nd]);
    } else if (real and inverse) {
        const temp_float = try allocLogicalGpuContiguous(out_shape, out_dtype, true);
        defer temp_float.release();
        try gpuCopyInplace(temp1_out, temp_float, .General);

        const inv_n_val: f32 = 1.0 / @as(f32, @floatFromInt(n));
        const one_dim = [_]c_int{1};
        const inv_n_arr = mlx.mlx_array_new_data(&inv_n_val, &one_dim, 1, .float32);
        if (inv_n_arr.ctx == null) return ext.Error.OutOfMemory;
        defer _ = mlx.mlx_array_free(inv_n_arr);

        var res_arr = mlx.mlx_array_new();
        if (mlx.mlx_multiply(&res_arr, temp_float.toArray(), inv_n_arr, mlx.mlx_default_gpu_stream_new()) != 0) {
            return ext.Error.UnsupportedOperation;
        }
        const out_b = mlx.logicalBoxFromArrPub(res_arr) orelse return ext.Error.InvalidShape;
        return out_b;
    } else if (inverse) {
        const inv_n_c = Complex{ .r = 1.0 / @as(f32, @floatFromInt(n)), .i = 0.0 };
        const one_dim = [_]c_int{1};
        const inv_n_arr = mlx.mlx_array_new_data(&inv_n_c, &one_dim, 1, .complex64);
        if (inv_n_arr.ctx == null) return ext.Error.OutOfMemory;
        defer _ = mlx.mlx_array_free(inv_n_arr);
        const inv_n_box = mlx.logicalBoxFromArrPub(inv_n_arr).?;

        const temp3 = try gpuUnaryComplex64(temp1_out, .Conjugate);
        defer temp3.release();
        return gpuMultiplyComplex64Inplace(temp3, inv_n_box, null);
    } else {
        temp1_out.retain();
        return temp1_out;
    }
}

/// The four-step kernels keep the position of an element in `int` (`fft/readwrite.h:261-265`, #1681).
pub const MAX_FOUR_STEP_ELEMENTS: u64 = 1 << 31;

/// The elements a four-step transform goes through. Bluestein pads each row to `bluestein_n`.
pub fn fourStepElements(plan: FFTPlan, shape: []const i32, axis: usize) u64 {
    var count: u64 = @intCast(if (plan.bluestein_n > 0) plan.bluestein_n else plan.n);
    for (shape, 0..) |d, i| {
        if (i != axis) count *|= @intCast(d);
    }
    return count;
}

/// Stock `four_step_fft` (`mlx/backend/metal/fft.cpp:498-529`).
fn fourStepFft(
    in_box: *LogicalBox,
    out_shape: []const i32,
    out_dtype: mlx_dtype,
    axis: usize,
    inverse: bool,
    real: bool,
    plan: FFTPlan,
    reuse_out: ?*LogicalBox,
) ext.Error!*LogicalBox {
    // Before the passes, because each one allocates an array of this size.
    try op_contract.checkCount(fourStepElements(plan, out_shape, axis), MAX_FOUR_STEP_ELEMENTS);
    if (plan.bluestein_n == -1) {
        const temp_shape = if (real and inverse) out_shape else in_box.meta().shapeSlice();
        const step0 = FourStepParams{ .required = true, .first_step = true, .n1 = plan.n1, .n2 = plan.n2 };
        const temp = try fftOpAlloc(in_box, temp_shape, .complex64, axis, inverse, real, step0, null);
        defer temp.release();
        const step1 = FourStepParams{ .required = true, .first_step = false, .n1 = plan.n1, .n2 = plan.n2 };
        return fftOpAlloc(temp, out_shape, out_dtype, axis, inverse, real, step1, reuse_out);
    }
    return multiUploadBluesteinFft(in_box, out_shape, out_dtype, axis, inverse, real, plan);
}

/// Stock `fft_op` (`mlx/backend/metal/fft.cpp:531-954`).
/// Returns a newly owned (retained) `*LogicalBox` holding the output with Stock's exact layout.
fn fftOpAlloc(
    in_raw: *LogicalBox,
    out_shape: []const i32,
    out_dtype: mlx_dtype,
    axis: usize,
    inverse: bool,
    real: bool,
    four_step_params: FourStepParams,
    reuse_out: ?*LogicalBox,
) ext.Error!*LogicalBox {
    const in_box = if (in_raw.meta().dtype == .complex64) try mlx.ensureGpuComplex64Box(in_raw) else blk: {
        in_raw.retain();
        break :blk in_raw;
    };
    defer in_box.release();

    const im = in_box.meta();
    const nd: usize = im.ndim;

    // Trivial skip (`fft.cpp:544-552`)
    var n: i32 = if (out_dtype == .float32) out_shape[axis] else im.shape[axis];
    if (n == 1) {
        if (im.dtype == out_dtype) {
            in_box.retain();
            return in_box;
        } else {
            const out = try allocLogicalGpuContiguous(out_shape, out_dtype, true);
            errdefer out.release();
            try gpuCopyInplace(in_box, out, .General);
            return out;
        }
    }

    if (four_step_params.required) {
        n = if (four_step_params.first_step) four_step_params.n1 else four_step_params.n2;
    }

    const plan = try planFft(n);
    if (plan.four_step) {
        return fourStepFft(in_box, out_shape, out_dtype, axis, inverse, real, plan, reuse_out);
    }

    const inplace = (reuse_out != null);
    const do_strided_load = !inplace and plan.bluestein_n < 0 and !four_step_params.required and !isContiguousFft(in_box, axis);

    // Prepare contiguous input if not doing strided load (`fft.cpp:607-637`)
    const in_contig: *LogicalBox = if (do_strided_load or isContiguousFft(in_box, axis)) blk: {
        in_box.retain();
        break :blk in_box;
    } else blk: {
        var inp_order: [MAX_DIMS]usize = undefined;
        _ = strideOrder(in_box, &inp_order);
        const strides = axisDenseStrides(im.shapeSlice(), inp_order[0..nd], axis);
        const chk = mlx.checkContiguityLayout(im.shapeSlice(), strides[0..nd]);
        var flags = im.flags;
        flags.col_contiguous = chk.col_contiguous;
        flags.row_contiguous = chk.row_contiguous;
        flags.contiguous = (chk.no_broadcast_data_size == im.elemCount());
        const l: TensorLayout = .{
            .ndim = @intCast(nd),
            .shape = im.shape,
            .strides = strides,
            .data_size = chk.no_broadcast_data_size,
            .flags = flags,
        };
        const x_copy = try allocLogicalGpuWithLayout(l, im.dtype, true);
        errdefer x_copy.release();
        try gpuCopyInplace(in_box, x_copy, .GeneralGeneral);
        break :blk x_copy;
    };
    defer in_contig.release();

    // Compute exact output layout (`fft.cpp:644-678`)
    var order: [MAX_DIMS]usize = undefined;
    var out_strides = in_contig.meta().strides;
    var out_data_size = in_contig.meta().data_size;
    var out_flags = in_contig.meta().flags;

    var out_elems: usize = 1;
    for (out_shape) |d| out_elems *= @intCast(d);

    if (!do_strided_load) {
        if (im.shape[axis] != out_shape[axis]) {
            for (0..nd) |i| {
                if (out_strides[i] != 1) {
                    out_strides[i] = @divTrunc(out_strides[i], im.shape[axis]) * out_shape[axis];
                }
            }
            out_data_size = (out_data_size / @as(usize, @intCast(im.shape[axis]))) * @as(usize, @intCast(out_shape[axis]));
        }
    } else {
        _ = strideOrder(in_box, &order);
        out_strides = axisDenseStrides(out_shape, order[0..nd], axis);
        out_data_size = out_elems;
        const chk = mlx.checkContiguityLayout(out_shape, out_strides[0..nd]);
        out_flags.contiguous = true;
        out_flags.row_contiguous = chk.row_contiguous;
        out_flags.col_contiguous = chk.col_contiguous;
    }

    var out_shp_arr: [MAX_DIMS]i32 = @splat(0);
    @memcpy(out_shp_arr[0..nd], out_shape[0..nd]);
    const out_layout: TensorLayout = .{
        .ndim = @intCast(nd),
        .shape = out_shp_arr,
        .strides = out_strides,
        .data_size = out_data_size,
        .flags = out_flags,
    };

    const out_box: *LogicalBox = if (reuse_out) |ro| blk: {
        ro.setOutputLayout(out_layout);
        ro.retain();
        break :blk ro;
    } else try allocLogicalGpuWithLayout(out_layout, out_dtype, true);
    errdefer out_box.release();

    // Collapse input batch dimensions for strided load (`fft.cpp:688-706`)
    var in_batch_adj: [MAX_DIMS]i32 = @splat(0);
    var in_strides_adj: [MAX_DIMS + 1]i64 = @splat(0);
    var batch_ndim: i32 = 0;
    if (do_strided_load) {
        var bshape: [MAX_DIMS]i32 = @splat(0);
        var bstrides: [MAX_DIMS]i64 = @splat(0);
        var b_len: usize = 0;
        for (order[0..nd]) |a| {
            if (a != axis) {
                bshape[b_len] = im.shape[a];
                bstrides[b_len] = im.strides[a];
                b_len += 1;
            }
        }
        if (b_len > 0) {
            const col = stock_binary.collapse_contiguous_dims(
                bshape[0..b_len],
                bstrides[0..b_len],
                bstrides[0..b_len],
                bstrides[0..b_len],
                std.math.maxInt(i32),
            );
            @memcpy(in_batch_adj[0..col.ndim], col.shape[0..col.ndim]);
            @memcpy(in_strides_adj[0..col.ndim], col.a_strides[0..col.ndim]);
            in_strides_adj[col.ndim] = im.strides[axis];
            batch_ndim = @intCast(col.ndim);
        } else {
            in_strides_adj[0] = im.strides[axis];
            batch_ndim = 0;
        }
    }

    const fft_size: i32 = if (plan.bluestein_n > 0) plan.bluestein_n else n;
    const power_of_2 = isPowerOf2(fft_size);
    const elems_per_thread = computeElemsPerThread(plan);
    const rader_m = @divTrunc(n, plan.rader_n);

    // Overall number of FFTs (`fft.cpp:741-754`)
    var size: usize = if (out_dtype == .float32) out_elems else im.elemCount();
    if (real and inverse and four_step_params.required) {
        size = out_elems;
    }
    const n_transforms: usize = size / @as(usize, @intCast(n));
    const total_batch_size: i32 = std.math.cast(i32, n_transforms) orelse return ext.Error.InvalidShape;

    const bluestein_twiddle_table_plan = [NUM_RADICES]i32{ 0, 0, 4, 0, 0, 0, 0, 0, 0 };
    const use_bluestein_twiddle_table = !real and
        plan.bluestein_n == BLUESTEIN_TWIDDLE_TABLE_FFT_SIZE and
        std.mem.eql(i32, &plan.stockham, &bluestein_twiddle_table_plan) and
        total_batch_size >= MIN_BLUESTEIN_TWIDDLE_TABLE_BATCH;

    const threads_per_fft: i32 = @divTrunc(fft_size + elems_per_thread - 1, elems_per_thread);
    var threadgroup_batch_size: i32 = @max(@divTrunc(MIN_THREADGROUP_MEM_SIZE, fft_size), 1);
    if (four_step_params.required or do_strided_load) {
        threadgroup_batch_size = @max(
            threadgroup_batch_size,
            @min(MIN_COALESCE_WIDTH, @divTrunc(MAX_STOCKHAM_FFT_SIZE, fft_size)),
        );
    }
    const threadgroup_mem_size: i32 = nextPowerOf2(threadgroup_batch_size * fft_size);
    std.debug.assert(threadgroup_mem_size <= MAX_STOCKHAM_FFT_SIZE);

    var batch_size = std.math.divCeil(i32, total_batch_size, threadgroup_batch_size) catch unreachable;
    if (real and !four_step_params.required) {
        batch_size = @divTrunc(batch_size + 1, 2);
    }

    // Build exact per-kernel FunctionConstants (only indices declared/referenced by that kernel,
    // because `qs_specialize` refuses unused function-constant indices!).
    // `inv_` (0) is dead-code-eliminated in `ReadWriter<float, float2>`, `ReadWriter<float2, float>`,
    // and four-step real passes except four-step IRFFT step 1 (`readwrite.h:450-750`).
    const uses_inv = (!real) or (four_step_params.required and !four_step_params.first_step and inverse);
    var fc: root.FnConstants = .{};
    if (uses_inv) {
        try fc.putBool(0, inverse);
    }
    try fc.putBool(1, power_of_2);
    try fc.putInt32(2, elems_per_thread);
    for (0..NUM_RADICES) |i| {
        try fc.putInt32(@intCast(4 + i), plan.stockham[i]);
    }

    const in_type_str: []const u8 = if (im.dtype == .float32) "float" else "float2";
    const out_type_str: []const u8 = if (out_dtype == .float32) "float" else "float2";

    var kname_buf: [96]u8 = @splat(0);
    const kname_s: []u8 = if (plan.bluestein_n > 0) blk: {
        // `use_bluestein_twiddle_table_` (22) is only referenced inside `if constexpr (tg_mem_size == 4096 && float2 && float2)`.
        if (threadgroup_mem_size == BLUESTEIN_TWIDDLE_TABLE_FFT_SIZE and !real) {
            try fc.putBool(22, use_bluestein_twiddle_table);
        }
        break :blk std.fmt.bufPrint(&kname_buf, "bluestein_fft_mem_{d}_{s}_{s}", .{ threadgroup_mem_size, in_type_str, out_type_str }) catch return ext.Error.InvalidShape;
    } else if (plan.rader_n > 1) blk: {
        try fc.putInt32(3, rader_m);
        for (0..NUM_RADICES) |i| {
            try fc.putInt32(@intCast(13 + i), plan.rader[i]);
        }
        try fc.putBool(50, do_strided_load);
        break :blk std.fmt.bufPrint(&kname_buf, "rader_fft_mem_{d}_{s}_{s}", .{ threadgroup_mem_size, in_type_str, out_type_str }) catch return ext.Error.InvalidShape;
    } else if (four_step_params.required) blk: {
        const step: i32 = if (four_step_params.first_step) 0 else 1;
        const real_s: []const u8 = if (real) "true" else "false";
        break :blk std.fmt.bufPrint(&kname_buf, "four_step_mem_{d}_{s}_{s}_{d}_{s}", .{ threadgroup_mem_size, in_type_str, out_type_str, step, real_s }) catch return ext.Error.InvalidShape;
    } else blk: {
        try fc.putBool(50, do_strided_load);
        break :blk std.fmt.bufPrint(&kname_buf, "fft_mem_{d}_{s}_{s}", .{ threadgroup_mem_size, in_type_str, out_type_str }) catch return ext.Error.InvalidShape;
    };
    kname_buf[kname_s.len] = 0;

    const group_dims = [3]u32{ 1, @intCast(threadgroup_batch_size), @intCast(threads_per_fft) };
    const grid_dims = [3]u32{ @intCast(batch_size), @intCast(threadgroup_batch_size), @intCast(threads_per_fft) };

    const in_ab = try in_contig.asGpuComplexOrDevice();
    const out_ab = try out_box.asGpuComplexOrDevice();

    if (plan.bluestein_n > 0) {
        const bc = try computeBluesteinConstants(n, plan.bluestein_n, if (use_bluestein_twiddle_table) BLUESTEIN_TWIDDLE_TABLE_SIZE else 0);
        defer bc.w_k.release();
        defer bc.w_q.release();
        const wq_ab = try bc.w_q.asGpuComplexOrDevice();
        const wk_ab = try bc.w_k.asGpuComplexOrDevice();
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                in_t: ext.Tensor,
                out_t: ext.Tensor,
                wq_t: ext.Tensor,
                wk_t: ext.Tensor,
                kn_buf: [96]u8,
                kn_len: usize,
                fc_v: root.FnConstants,
                use_tw: bool,
                n_v: i32,
                bn_v: i32,
                tbs: i32,
                g_dims: [3]u32,
                tg_dims: [3]u32,
                nt: u64,
            ) ext.Error!void {
                const facts: op_contract.Facts(FftArg) = .init(.{
                    .in = in_t.facts(),
                    .out = out_t.facts(),
                    .aux0 = wq_t.facts(),
                    .aux1 = wk_t.facts(),
                    .aux2 = null,
                });
                const v = try op_contract.validate(&FFT_CONTRACT, .stock, &facts, .{ .n_transforms = nt });
                if (use_tw) {
                    const tw_pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                        ctx.dev,
                        .msl,
                        metal_units.get(.kg_ops_mlx_fft).source,
                        "generate_bluestein_twiddles",
                        .mlx_stock,
                        &.none,
                    );
                    try enc.bindPipeline(v.ticket(), tw_pso);
                    const wq_tw = try wq_t.advanceBytes(@as(usize, @intCast(bn_v)) * 8);
                    try enc.setTensor(wq_tw, 0);
                    const tw_sz: u32 = @intCast(BLUESTEIN_TWIDDLE_TABLE_SIZE);
                    try enc.launchThreads(v.ticket(), .{ tw_sz, 1, 1 }, .{ @min(tw_sz, tw_pso.max_tg_threads), 1, 1 });
                    enc.memoryBarrierBuffers();
                }
                const kn: [:0]const u8 = kn_buf[0..kn_len :0];
                const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                    ctx.dev,
                    .msl,
                    metal_units.get(.kg_ops_mlx_fft).source,
                    kn,
                    .mlx_stock,
                    &fc_v,
                );
                try enc.bindSpecializedPipeline(v.ticket(), pso, &fc_v);
                try enc.setTensorReadOnly(in_t, 0);
                try enc.setTensor(out_t, 1);
                try enc.setTensorReadOnly(wq_t, 2);
                try enc.setTensorReadOnly(wk_t, 3);
                var nv = n_v;
                var bnv = bn_v;
                var tbv = tbs;
                try enc.setValue(i32, &nv, 4);
                try enc.setValue(i32, &bnv, 5);
                try enc.setValue(i32, &tbv, 6);
                try enc.launchThreads(v.ticket(), g_dims, tg_dims);
            }
        };
        if (use_bluestein_twiddle_table) {
            try mlx.encodeComplexOp(&.{ in_ab, wk_ab }, &.{ out_ab, wq_ab }, Runner.run, .{
                try in_ab.gpuTensorAllowComplex64(),
                try out_ab.gpuTensorAllowComplex64(),
                try wq_ab.gpuTensorAllowComplex64(),
                try wk_ab.gpuTensorAllowComplex64(),
                kname_buf,
                kname_s.len,
                fc,
                use_bluestein_twiddle_table,
                n,
                plan.bluestein_n,
                total_batch_size,
                grid_dims,
                group_dims,
                @as(u64, @intCast(n_transforms)),
            });
        } else {
            try mlx.encodeComplexOp(&.{ in_ab, wq_ab, wk_ab }, &.{out_ab}, Runner.run, .{
                try in_ab.gpuTensorAllowComplex64(),
                try out_ab.gpuTensorAllowComplex64(),
                try wq_ab.gpuTensorAllowComplex64(),
                try wk_ab.gpuTensorAllowComplex64(),
                kname_buf,
                kname_s.len,
                fc,
                use_bluestein_twiddle_table,
                n,
                plan.bluestein_n,
                total_batch_size,
                grid_dims,
                group_dims,
                @as(u64, @intCast(n_transforms)),
            });
        }
    } else if (plan.rader_n > 1) {
        const rc = try computeRadersConstants(plan.rader_n);
        defer rc.b_q.release();
        defer rc.g_q.release();
        defer rc.g_minus_q.release();
        const bq_ab = try rc.b_q.asGpuComplexOrDevice();
        const gq_ab = try rc.g_q.asGpuComplexOrDevice();
        const gmq_ab = try rc.g_minus_q.asGpuComplexOrDevice();
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                in_t: ext.Tensor,
                out_t: ext.Tensor,
                bq_t: ext.Tensor,
                gq_t: ext.Tensor,
                gmq_t: ext.Tensor,
                kn_buf: [96]u8,
                kn_len: usize,
                fc_v: root.FnConstants,
                n_v: i32,
                tbs: i32,
                rn_v: i32,
                strided: bool,
                b_nd: i32,
                b_shp: [MAX_DIMS]i32,
                b_str: [MAX_DIMS + 1]i64,
                g_dims: [3]u32,
                tg_dims: [3]u32,
                nt: u64,
            ) ext.Error!void {
                const facts: op_contract.Facts(FftArg) = .init(.{
                    .in = in_t.facts(),
                    .out = out_t.facts(),
                    .aux0 = bq_t.facts(),
                    .aux1 = gq_t.facts(),
                    .aux2 = gmq_t.facts(),
                });
                const v = try op_contract.validate(&FFT_CONTRACT, .stock, &facts, .{ .n_transforms = nt });
                const kn: [:0]const u8 = kn_buf[0..kn_len :0];
                const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                    ctx.dev,
                    .msl,
                    metal_units.get(.kg_ops_mlx_fft).source,
                    kn,
                    .mlx_stock,
                    &fc_v,
                );
                try enc.bindSpecializedPipeline(v.ticket(), pso, &fc_v);
                try enc.setTensorReadOnly(in_t, 0);
                try enc.setTensor(out_t, 1);
                try enc.setTensorReadOnly(bq_t, 2);
                try enc.setTensorReadOnly(gq_t, 3);
                try enc.setTensorReadOnly(gmq_t, 4);
                var nv = n_v;
                var tbv = tbs;
                var rnv = rn_v;
                try enc.setValue(i32, &nv, 5);
                try enc.setValue(i32, &tbv, 6);
                try enc.setValue(i32, &rnv, 7);
                if (strided) {
                    var bnd = b_nd;
                    try enc.setValue(i32, &bnd, 8);
                    const shp_bytes: usize = @max(@as(usize, @intCast(b_nd)), 1) * @sizeOf(i32);
                    try enc.setBytes(@ptrCast(&b_shp), shp_bytes, 9);
                    const str_bytes: usize = (@as(usize, @intCast(b_nd)) + 1) * @sizeOf(i64);
                    try enc.setBytes(@ptrCast(&b_str), str_bytes, 10);
                }
                try enc.launchThreads(v.ticket(), g_dims, tg_dims);
            }
        };
        try mlx.encodeComplexOp(&.{ in_ab, bq_ab, gq_ab, gmq_ab }, &.{out_ab}, Runner.run, .{
            try in_ab.gpuTensorAllowComplex64(),
            try out_ab.gpuTensorAllowComplex64(),
            try bq_ab.gpuTensorAllowComplex64(),
            try gq_ab.gpuTensorAllowComplex64(),
            try gmq_ab.gpuTensorAllowComplex64(),
            kname_buf,
            kname_s.len,
            fc,
            n,
            total_batch_size,
            plan.rader_n,
            do_strided_load,
            batch_ndim,
            in_batch_adj,
            in_strides_adj,
            grid_dims,
            group_dims,
            @as(u64, @intCast(n_transforms)),
        });
    } else if (four_step_params.required) {
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                in_t: ext.Tensor,
                out_t: ext.Tensor,
                kn_buf: [96]u8,
                kn_len: usize,
                fc_v: root.FnConstants,
                n1_v: i32,
                n2_v: i32,
                tbs: i32,
                g_dims: [3]u32,
                tg_dims: [3]u32,
                nt: u64,
            ) ext.Error!void {
                const facts: op_contract.Facts(FftArg) = .init(.{
                    .in = in_t.facts(),
                    .out = out_t.facts(),
                    .aux0 = null,
                    .aux1 = null,
                    .aux2 = null,
                });
                const v = try op_contract.validate(&FFT_CONTRACT, .stock, &facts, .{ .n_transforms = nt });
                const kn: [:0]const u8 = kn_buf[0..kn_len :0];
                const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                    ctx.dev,
                    .msl,
                    metal_units.get(.kg_ops_mlx_fft).source,
                    kn,
                    .mlx_stock,
                    &fc_v,
                );
                try enc.bindSpecializedPipeline(v.ticket(), pso, &fc_v);
                try enc.setTensorReadOnly(in_t, 0);
                try enc.setTensor(out_t, 1);
                var n1v = n1_v;
                var n2v = n2_v;
                var tbv = tbs;
                try enc.setValue(i32, &n1v, 2);
                try enc.setValue(i32, &n2v, 3);
                try enc.setValue(i32, &tbv, 4);
                try enc.launchThreads(v.ticket(), g_dims, tg_dims);
            }
        };
        try mlx.encodeComplexOp(&.{in_ab}, &.{out_ab}, Runner.run, .{
            try in_ab.gpuTensorAllowComplex64(),
            try out_ab.gpuTensorAllowComplex64(),
            kname_buf,
            kname_s.len,
            fc,
            four_step_params.n1,
            four_step_params.n2,
            total_batch_size,
            grid_dims,
            group_dims,
            @as(u64, @intCast(n_transforms)),
        });
    } else {
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                in_t: ext.Tensor,
                out_t: ext.Tensor,
                kn_buf: [96]u8,
                kn_len: usize,
                fc_v: root.FnConstants,
                n_v: i32,
                tbs: i32,
                strided: bool,
                b_nd: i32,
                b_shp: [MAX_DIMS]i32,
                b_str: [MAX_DIMS + 1]i64,
                g_dims: [3]u32,
                tg_dims: [3]u32,
                nt: u64,
            ) ext.Error!void {
                const facts: op_contract.Facts(FftArg) = .init(.{
                    .in = in_t.facts(),
                    .out = out_t.facts(),
                    .aux0 = null,
                    .aux1 = null,
                    .aux2 = null,
                });
                const v = try op_contract.validate(&FFT_CONTRACT, .stock, &facts, .{ .n_transforms = nt });
                const kn: [:0]const u8 = kn_buf[0..kn_len :0];
                const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
                    ctx.dev,
                    .msl,
                    metal_units.get(.kg_ops_mlx_fft).source,
                    kn,
                    .mlx_stock,
                    &fc_v,
                );
                try enc.bindSpecializedPipeline(v.ticket(), pso, &fc_v);
                try enc.setTensorReadOnly(in_t, 0);
                try enc.setTensor(out_t, 1);
                var nv = n_v;
                var tbv = tbs;
                try enc.setValue(i32, &nv, 2);
                try enc.setValue(i32, &tbv, 3);
                if (strided) {
                    var bnd = b_nd;
                    try enc.setValue(i32, &bnd, 8);
                    const shp_bytes: usize = @max(@as(usize, @intCast(b_nd)), 1) * @sizeOf(i32);
                    try enc.setBytes(@ptrCast(&b_shp), shp_bytes, 9);
                    const str_bytes: usize = (@as(usize, @intCast(b_nd)) + 1) * @sizeOf(i64);
                    try enc.setBytes(@ptrCast(&b_str), str_bytes, 10);
                }
                try enc.launchThreads(v.ticket(), g_dims, tg_dims);
            }
        };
        try mlx.encodeComplexOp(&.{in_ab}, &.{out_ab}, Runner.run, .{
            try in_ab.gpuTensorAllowComplex64(),
            try out_ab.gpuTensorAllowComplex64(),
            kname_buf,
            kname_s.len,
            fc,
            n,
            total_batch_size,
            do_strided_load,
            batch_ndim,
            in_batch_adj,
            in_strides_adj,
            grid_dims,
            group_dims,
            @as(u64, @intCast(n_transforms)),
        });
    }

    return out_box;
}

/// Stock `nd_fft_op` (`mlx/backend/metal/fft.cpp:975-1020`).
fn ndFftOpGpu(
    in_box: *LogicalBox,
    out_shape: []const i32,
    out_dtype: mlx_dtype,
    axes: []const usize,
    inverse: bool,
    real: bool,
) ext.Error!*LogicalBox {
    var filtered: [MAX_DIMS]usize = undefined;
    var f_len: usize = 0;
    for (axes) |ax| {
        if (in_box.meta().shape[ax] != 1 or (real and ax == axes[axes.len - 1])) {
            filtered[f_len] = ax;
            f_len += 1;
        }
    }
    if (f_len == 0) {
        in_box.retain();
        return in_box;
    }
    if (f_len == 1) {
        return fftOpAlloc(in_box, out_shape, out_dtype, filtered[0], inverse, real, .{}, null);
    }

    const temp_shape = if (inverse) in_box.meta().shapeSlice() else out_shape;
    var temp_arrs: [2]?*LogicalBox = .{ null, null };
    defer for (temp_arrs) |t| if (t) |b| b.release();

    var final_out: ?*LogicalBox = null;
    errdefer if (final_out) |fo| fo.release();

    var i: usize = f_len;
    while (i > 0) {
        i -= 1;
        const reverse_index = f_len - i - 1;
        var inplace = (reverse_index >= 2) and (i != 0);
        const index = if (inverse) reverse_index else i;
        const axis = filtered[index];
        const step_real = real and (index == f_len - 1);

        const in_arr: *LogicalBox = if (i == f_len - 1) in_box else temp_arrs[i % 2].?;
        const out_slot = 1 - (i % 2);
        const step_out_shape = if (i == 0) out_shape else temp_shape;
        const step_out_dtype: mlx_dtype = if (i == 0) out_dtype else .complex64;

        var reuse: ?*LogicalBox = null;
        if (inplace) {
            if (!fftSupportsInplace(in_arr.meta().shape[axis])) {
                inplace = false;
            } else {
                reuse = temp_arrs[out_slot];
            }
        }

        const step_res = try fftOpAlloc(in_arr, step_out_shape, step_out_dtype, axis, inverse, step_real, .{}, reuse);
        if (i == 0) {
            final_out = step_res;
        } else {
            if (temp_arrs[out_slot]) |old| old.release();
            temp_arrs[out_slot] = step_res;
        }
    }
    return final_out.?;
}

// ── CPU stream fallback (`mlx/backend/cpu/fft.cpp:47-113`) ──────────────────

/// True when two views have the same shape except along `axis`.
fn sameShapeOffAxis(a: *const HostView, b: *const HostView, axis: ?usize) bool {
    if (a.ndim != b.ndim) return false;
    for (0..a.ndim) |d| {
        if (axis != null and d == axis.?) continue;
        if (a.shape[d] != b.shape[d]) return false;
    }
    return true;
}

/// Stock `pocketfft::c2c` (`pocketfft.h:3120-3165, 3383-3393`): transforms `in_v` into `out_v` (same
/// shape) along `axes`, applying `fct` on `axes[0]` and `1.0` on all remaining axes. `in_v` may be
/// `out_v` (an in-place pass).
fn cpuPocketfftC2C(
    in_v: *const HostView,
    out_v: *const HostView,
    axes: []const usize,
    forward: bool,
    fct_in: f32,
) ext.Error!void {
    if (!sameShapeOffAxis(in_v, out_v, null)) return ext.Error.InvalidShape;
    var fct = fct_in;
    for (axes, 0..) |ax, iax| {
        const axis_len: usize = @intCast(out_v.shape[ax]);
        const tmp = std.heap.c_allocator.alloc(Complex, axis_len) catch return ext.Error.OutOfMemory;
        defer std.heap.c_allocator.free(tmp);

        const src_v = if (iax == 0) in_v else out_v;
        for (0..out_v.lineCount(ax)) |oi| {
            const src = src_v.lineAt(ax, oi);
            const dst = out_v.lineAt(ax, oi);
            for (0..axis_len) |k| tmp[k] = src.get(Complex, k);
            pocketfft.c2c1dInplace(std.heap.c_allocator, tmp, fct, forward) catch return ext.Error.OutOfMemory;
            for (0..axis_len) |k| dst.set(Complex, k, tmp[k]);
        }
        fct = 1.0;
    }
}

/// Stock `pocketfft::general_r2c` (`pocketfft.h:3239-3292`): 1D real-to-complex along `axis`.
fn cpuPocketfftR2C1D(
    in_v: *const HostView,
    out_v: *const HostView,
    axis: usize,
    forward: bool,
    fct: f32,
) ext.Error!void {
    if (!sameShapeOffAxis(in_v, out_v, axis)) return ext.Error.InvalidShape;
    const len: usize = @intCast(in_v.shape[axis]);
    if (out_v.shape[axis] != @divTrunc(in_v.shape[axis], 2) + 1) return ext.Error.InvalidShape;
    const tdata = std.heap.c_allocator.alloc(f32, len) catch return ext.Error.OutOfMemory;
    defer std.heap.c_allocator.free(tdata);

    for (0..in_v.lineCount(axis)) |oi| {
        const src = in_v.lineAt(axis, oi);
        const dst = out_v.lineAt(axis, oi);
        for (0..len) |k| tdata[k] = src.get(f32, k);
        pocketfft.r2r1dInplace(std.heap.c_allocator, tdata, fct, true) catch return ext.Error.OutOfMemory;

        dst.set(Complex, 0, .{ .r = tdata[0], .i = 0.0 });
        var i: usize = 1;
        var ii: usize = 1;
        if (forward) {
            while (i + 1 < len) : ({
                i += 2;
                ii += 1;
            }) {
                dst.set(Complex, ii, .{ .r = tdata[i], .i = tdata[i + 1] });
            }
        } else {
            while (i + 1 < len) : ({
                i += 2;
                ii += 1;
            }) {
                dst.set(Complex, ii, .{ .r = tdata[i], .i = -tdata[i + 1] });
            }
        }
        if (i < len) {
            dst.set(Complex, ii, .{ .r = tdata[i], .i = 0.0 });
        }
    }
}

/// Stock `pocketfft::general_c2r` (`pocketfft.h:3293-3365`): 1D complex-to-real along `axis`.
fn cpuPocketfftC2R1D(
    in_v: *const HostView,
    out_v: *const HostView,
    axis: usize,
    forward: bool,
    fct: f32,
) ext.Error!void {
    if (!sameShapeOffAxis(in_v, out_v, axis)) return ext.Error.InvalidShape;
    const len: usize = @intCast(out_v.shape[axis]);
    if (in_v.shape[axis] < @divTrunc(out_v.shape[axis], 2) + 1) return ext.Error.InvalidShape;
    const tdata = std.heap.c_allocator.alloc(f32, len) catch return ext.Error.OutOfMemory;
    defer std.heap.c_allocator.free(tdata);

    for (0..out_v.lineCount(axis)) |oi| {
        const src = in_v.lineAt(axis, oi);
        const dst = out_v.lineAt(axis, oi);
        tdata[0] = src.get(Complex, 0).r;
        var i: usize = 1;
        var ii: usize = 1;
        if (forward) {
            while (i + 1 < len) : ({
                i += 2;
                ii += 1;
            }) {
                const v = src.get(Complex, ii);
                tdata[i] = v.r;
                tdata[i + 1] = -v.i;
            }
        } else {
            while (i + 1 < len) : ({
                i += 2;
                ii += 1;
            }) {
                const v = src.get(Complex, ii);
                tdata[i] = v.r;
                tdata[i + 1] = v.i;
            }
        }
        if (i < len) {
            tdata[i] = src.get(Complex, ii).r;
        }
        pocketfft.r2r1dInplace(std.heap.c_allocator, tdata, fct, false) catch return ext.Error.OutOfMemory;
        for (0..len) |k| dst.set(f32, k, tdata[k]);
    }
}

/// Stock `FFT::eval_cpu` (`mlx/backend/cpu/fft.cpp:11-113`): dispatches directly to
/// `pocketfft::c2c`, `pocketfft::r2c`, and `pocketfft::c2r` with exact first-axis scaling.
fn evalFftCpu(
    in_box: *LogicalBox,
    out_shape: []const i32,
    out_dtype: mlx_dtype,
    axes: []const usize,
    inverse: bool,
    real: bool,
) ext.Error!*LogicalBox {
    @setFloatMode(.strict);
    _ = real;
    try in_box.ensureHostReadable();
    const im = in_box.meta();
    const nd: usize = im.ndim;

    const out_box = try allocLogicalGpuContiguous(out_shape, out_dtype, false);
    errdefer out_box.release();
    if (out_box.meta().elemCount() == 0) return out_box;

    var full_shape: [MAX_DIMS]i32 = @splat(0);
    if (out_dtype == .float32) {
        @memcpy(full_shape[0..nd], out_shape[0..nd]);
    } else {
        @memcpy(full_shape[0..nd], im.shapeSlice());
    }

    var scale: f32 = 1.0;
    if (inverse) {
        var nelem: usize = 1;
        for (axes) |ax| nelem *= @intCast(full_shape[ax]);
        scale /= @as(f32, @floatFromInt(nelem));
    }

    const in_v = try mlx.hostViewOf(in_box);
    const out_v = try mlx.hostViewOf(out_box);
    const forward = !inverse;

    if (im.dtype == .complex64 and out_dtype == .complex64) {
        // `pocketfft::c2c(shape, strides_in, strides_out, axes, !inverse, in_ptr, out_ptr, scale)`
        try cpuPocketfftC2C(&in_v, &out_v, axes, forward, scale);
    } else if (im.dtype == .float32 and out_dtype == .complex64) {
        // `pocketfft::r2c(shape_in, strides_in, strides_out, axes, !inverse, in_ptr, out_ptr, scale)`:
        // 1D r2c on axes.back() with `scale`, then c2c on axes[0..axes.len-1] with `1.0`.
        const r_ax = axes[axes.len - 1];
        try cpuPocketfftR2C1D(&in_v, &out_v, r_ax, forward, scale);
        if (axes.len > 1) {
            try cpuPocketfftC2C(&out_v, &out_v, axes[0 .. axes.len - 1], forward, 1.0);
        }
    } else if (im.dtype == .complex64 and out_dtype == .float32) {
        // `pocketfft::c2r(shape_out, strides_in, strides_out, axes, !inverse, in_ptr, out_ptr, scale)`:
        // if 1 axis, 1D c2r with `scale`; else c2c on axes[0..axes.len-1] with `1.0` into contiguous
        // tmp, then 1D c2r on axes.back() with `scale`.
        const r_ax = axes[axes.len - 1];
        if (axes.len == 1) {
            try cpuPocketfftC2R1D(&in_v, &out_v, r_ax, forward, scale);
        } else {
            var shape_in = full_shape;
            shape_in[r_ax] = @divTrunc(out_shape[r_ax], 2) + 1;
            var nval: usize = 1;
            for (shape_in[0..nd]) |dim| nval *= @intCast(dim);
            const tmp = std.heap.c_allocator.alloc(Complex, nval) catch return ext.Error.OutOfMemory;
            defer std.heap.c_allocator.free(tmp);
            const tmp_v = HostView.dense(@ptrCast(tmp.ptr), @sizeOf(Complex), shape_in[0..nd]) catch return ext.Error.InvalidShape;
            try cpuPocketfftC2C(&in_v, &tmp_v, axes[0 .. axes.len - 1], forward, 1.0);
            try cpuPocketfftC2R1D(&tmp_v, &out_v, r_ax, forward, scale);
        }
    } else {
        return ext.Error.InvalidDType;
    }

    return out_box;
}

// ── Frontend (`mlx/fft.cpp:33-136`) ─────────────────────────────────────────

fn fftImpl(
    res: *mlx_array,
    a: mlx_array,
    n_ptr: ?[*]const c_int,
    n_num: usize,
    axes_ptr: ?[*]const c_int,
    axes_num: usize,
    real: bool,
    inverse: bool,
    norm: mlx_fft_norm,
    s: mlx_stream,
) c_int {
    const src = mlx.logicalBoxFromArrPub(a) orelse return mlx.failOp("fftImpl", "invalid argument", &.{a});
    if (src.isEmpty()) return mlx.failErr("[fftn] Empty array.");
    const sm = src.meta();
    const nd: usize = sm.ndim;
    if (nd < 1) return mlx.failErr("[fftn] Requires array with at least one dimension.");
    if (n_num != axes_num) return mlx.failErr("[fftn] Shape and axes have different sizes.");
    if (axes_num == 0) return mlx.mlx_array_set(res, a);
    if (axes_num > MAX_DIMS) return mlx.failErr("[fftn] Too many axes.");

    const np = n_ptr orelse return mlx.failErr("[fftn] Null n pointer.");
    const ap = axes_ptr orelse return mlx.failErr("[fftn] Null axes pointer.");

    var valid_axes: [MAX_DIMS]usize = undefined;
    var n_vals: [MAX_DIMS]i32 = undefined;
    var seen_mask: u16 = 0;
    for (0..axes_num) |i| {
        const raw_ax: i32 = @intCast(ap[i]);
        const ax_i32: i32 = if (raw_ax < 0) raw_ax + @as(i32, @intCast(nd)) else raw_ax;
        if (ax_i32 < 0 or ax_i32 >= @as(i32, @intCast(nd))) {
            return mlx.failErr("[fftn] Invalid axis received for array.");
        }
        const ax: usize = @intCast(ax_i32);
        const bit = @as(u16, 1) << @intCast(ax);
        if ((seen_mask & bit) != 0) {
            return mlx.failErr("[fftn] Duplicated axis received.");
        }
        seen_mask |= bit;
        valid_axes[i] = ax;

        const nv: i32 = @intCast(np[i]);
        if (nv <= 0) return mlx.failErr("[fftn] Invalid FFT output size requested.");
        n_vals[i] = nv;
    }

    var in_shape: [MAX_DIMS]i32 = @splat(0);
    @memcpy(in_shape[0..nd], sm.shapeSlice());
    for (0..axes_num) |i| in_shape[valid_axes[i]] = n_vals[i];
    if (real and inverse) {
        in_shape[valid_axes[axes_num - 1]] = @divTrunc(n_vals[axes_num - 1], 2) + 1;
    }

    var any_greater = false;
    var any_less = false;
    for (0..nd) |i| {
        if (in_shape[i] > sm.shape[i]) any_greater = true;
        if (in_shape[i] < sm.shape[i]) any_less = true;
    }

    var cur = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cur);
    if (mlx.mlx_array_set(&cur, a) != 0) return mlx.failOpInner("fftImpl", &.{a});

    if (any_less) {
        var starts: [MAX_DIMS]c_int = @splat(0);
        var stops: [MAX_DIMS]c_int = @splat(0);
        const strides_one: [MAX_DIMS]c_int = @splat(1);
        for (0..nd) |i| stops[i] = @min(in_shape[i], sm.shape[i]);
        var sliced = mlx.mlx_array_new();
        if (mlx.mlx_slice(&sliced, cur, &starts, nd, &stops, nd, &strides_one, nd, s) != 0) {
            _ = mlx.mlx_array_free(sliced);
            return mlx.failOp("fftImpl", "invalid argument", &.{a});
        }
        _ = mlx.mlx_array_free(cur);
        cur = sliced;
    }

    if (any_greater) {
        // Zero-pad into `in_shape` (matching `mlx/fft.cpp:97-100`: `tmp = zeros(in_shape, a.dtype); slice_update(tmp, in, 0..in.shape)`).
        var cur_box = mlx.logicalBoxFromArrPub(cur) orelse return mlx.failOp("fftImpl", "invalid argument", &.{a});
        const pad_box = if (sm.dtype == .complex64) blk: {
            if (mlx.isCpuStream(s)) {
                cur_box.ensureHostReadable() catch |err_val| return mlx.failOpErr("fftImpl", err_val, &.{a});
                const tmp_b = allocLogicalGpuContiguous(in_shape[0..nd], .complex64, false) catch |err_val| return mlx.failOpErr("fftImpl", err_val, &.{a});
                const nb = tmp_b.meta().nbytes();
                if (nb > 0) @memset(tmp_b.hostPtrAfterEnsure().?[0..nb], 0);
                // Copy interior on host.
                if (cur_box.meta().elemCount() > 0) {
                    const origin: [MAX_DIMS]i64 = @splat(0);
                    const tmp_v = mlx.hostViewOf(tmp_b) catch |err_val| {
                        tmp_b.release();
                        return mlx.failOpErr("fftImpl", err_val, &.{a});
                    };
                    mlx.copyIntoWindow(tmp_v, origin[0..nd], cur_box) catch |err_val| {
                        tmp_b.release();
                        return mlx.failOpErr("fftImpl", err_val, &.{a});
                    };
                }
                break :blk tmp_b;
            }
            const tmp_b = allocZeroComplex64Gpu(in_shape[0..nd]) catch |err_val| return mlx.failOpErr("fftImpl", err_val, &.{a});
            errdefer tmp_b.release();
            if (cur_box.meta().elemCount() > 0) {
                gpuCopyInplaceWithByteOffset(cur_box, tmp_b, 0, .GeneralGeneral) catch {
                    tmp_b.release();
                    return mlx.failOp("fftImpl", "invalid argument", &.{a});
                };
            }
            break :blk tmp_b;
        } else blk: {
            var low_pad: [MAX_DIMS]c_int = @splat(0);
            var high_pad: [MAX_DIMS]c_int = @splat(0);
            var pad_axes: [MAX_DIMS]c_int = @splat(0);
            for (0..nd) |i| {
                pad_axes[i] = @intCast(i);
                high_pad[i] = in_shape[i] - cur_box.meta().shape[i];
            }
            var zero_val = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(zero_val);
            if (mlx.mlx_zeros(&zero_val, null, 0, sm.dtype, s) != 0) return mlx.failOpInner("fftImpl", &.{a});
            var padded = mlx.mlx_array_new();
            if (mlx.mlx_pad(&padded, cur, &pad_axes, nd, &low_pad, nd, &high_pad, nd, zero_val, "constant", s) != 0) {
                _ = mlx.mlx_array_free(padded);
                return mlx.failOp("fftImpl", "invalid argument", &.{a});
            }
            _ = mlx.mlx_array_free(cur);
            cur = padded;
            break :blk null;
        };
        if (pad_box) |pb| {
            _ = mlx.mlx_array_free(cur);
            cur = mlx.arrFromLogicalPub(pb);
        }
    }

    var out_shape = in_shape;
    if (real) {
        const ax = valid_axes[axes_num - 1];
        out_shape[ax] = if (inverse) n_vals[axes_num - 1] else @divTrunc(out_shape[ax], 2) + 1;
    }

    const in_type: mlx_dtype = if (real and !inverse) .float32 else .complex64;
    const out_type: mlx_dtype = if (real and inverse) .float32 else .complex64;

    // `astype(in, in_type, s)` (`mlx/fft.cpp:117`)
    var typed_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(typed_in);
    if (mlx.mlx_array_dtype(cur) == in_type) {
        if (mlx.mlx_array_set(&typed_in, cur) != 0) return mlx.failOpInner("fftImpl", &.{a});
    } else {
        if (mlx.mlx_astype(&typed_in, cur, in_type, s) != 0) return mlx.failOpInner("fftImpl", &.{a});
    }

    const in_box = mlx.logicalBoxFromArrPub(typed_in) orelse return mlx.failOp("fftImpl", "invalid argument", &.{a});

    var out_elems: usize = 1;
    for (out_shape[0..nd]) |d| out_elems *= @intCast(d);

    const out_box: *LogicalBox = if (out_elems == 0)
        (allocLogicalGpuContiguous(out_shape[0..nd], out_type, !mlx.isCpuStream(s)) catch |err_val| return mlx.failOpErr("fftImpl", err_val, &.{a}))
    else if (mlx.isCpuStream(s))
        (evalFftCpu(in_box, out_shape[0..nd], out_type, valid_axes[0..axes_num], inverse, real) catch |err_val| return mlx.failOpErr("fftImpl", err_val, &.{a}))
    else if (axes_num > 1)
        (ndFftOpGpu(in_box, out_shape[0..nd], out_type, valid_axes[0..axes_num], inverse, real) catch |err_val| return mlx.failOpErr("fftImpl", err_val, &.{a}))
    else
        (fftOpAlloc(in_box, out_shape[0..nd], out_type, valid_axes[0], inverse, real, .{}, null) catch |err_val| return mlx.failOpErr("fftImpl", err_val, &.{a}));

    const scale = fftScaleFactor(n_vals[0..axes_num], norm, inverse) catch {
        out_box.release();
        return mlx.failErr("[fftn] Invalid FFT normalization mode.");
    };

    if (scale != 1.0) {
        const out_arr = mlx.arrFromLogicalPub(out_box);
        defer _ = mlx.mlx_array_free(out_arr);
        var scale_arr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scale_arr);
        if (out_type == .float32) {
            const sc_f32: f32 = @floatCast(scale);
            scale_arr = mlx.mlx_array_new_data(&sc_f32, null, 0, .float32);
        } else {
            const sc_c64 = Complex{ .r = @floatCast(scale), .i = 0.0 };
            scale_arr = mlx.mlx_array_new_data(&sc_c64, null, 0, .complex64);
        }
        if (scale_arr.ctx == null) return mlx.failOp("fftImpl", "invalid argument", &.{a});
        return mlx.mlx_multiply(res, out_arr, scale_arr, s);
    }

    mlx.assignLogicalResultPub(res, out_box);
    return 0;
}

// ── Public C-ABI entry points (`mlx-c.tsv`) ─────────────────────────────────

pub fn mlx_fft_fftn(
    res: *mlx_array,
    a: mlx_array,
    n: ?[*]const c_int,
    n_num: usize,
    axes: ?[*]const c_int,
    axes_num: usize,
    norm: mlx_fft_norm,
    s: mlx_stream,
) callconv(.c) c_int {
    return fftImpl(res, a, n, n_num, axes, axes_num, false, false, norm, s);
}

pub fn mlx_fft_ifftn(
    res: *mlx_array,
    a: mlx_array,
    n: ?[*]const c_int,
    n_num: usize,
    axes: ?[*]const c_int,
    axes_num: usize,
    norm: mlx_fft_norm,
    s: mlx_stream,
) callconv(.c) c_int {
    return fftImpl(res, a, n, n_num, axes, axes_num, false, true, norm, s);
}

pub fn mlx_fft_rfftn(
    res: *mlx_array,
    a: mlx_array,
    n: ?[*]const c_int,
    n_num: usize,
    axes: ?[*]const c_int,
    axes_num: usize,
    norm: mlx_fft_norm,
    s: mlx_stream,
) callconv(.c) c_int {
    return fftImpl(res, a, n, n_num, axes, axes_num, true, false, norm, s);
}

pub fn mlx_fft_irfftn(
    res: *mlx_array,
    a: mlx_array,
    n: ?[*]const c_int,
    n_num: usize,
    axes: ?[*]const c_int,
    axes_num: usize,
    norm: mlx_fft_norm,
    s: mlx_stream,
) callconv(.c) c_int {
    return fftImpl(res, a, n, n_num, axes, axes_num, true, true, norm, s);
}
