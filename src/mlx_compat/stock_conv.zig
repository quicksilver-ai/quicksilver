// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `Convolution` on Metal: `mlx/backend/metal/conv.cpp`.
//!
//! 1. `dispatch_conv_1D`, `dispatch_conv_2D`, `dispatch_conv_3D`: stock's choice between depthwise,
//!    winograd, implicit GEMM (steel), general implicit GEMM, and unfold + GEMM.
//! 2. The `encode*` functions run the chosen kernels from MLX's own `conv.metal`,
//!    `steel_conv.metal`, `steel_conv_general.metal` and `steel_conv_3d.metal`.
//!
//! The parts of a route that are other ops in stock (pad, copy, add, steel_matmul) stay ops here;
//! `mlx.zig` composes them.

const std = @import("std");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const stock_route = @import("stock_route.zig");
const stock_binary = @import("stock_binary.zig");
const stock_contract = @import("stock_contract.zig");

pub const FloatDType = stock_route.FloatDType;
pub const KernelName = stock_route.KernelName;

/// `MLXConvParams<NDIM>` (kernels/steel/conv/params.h:5-47).
pub fn MLXConvParams(comptime NDIM: usize) type {
    return extern struct {
        pub const qs_kernel_abi: @import("quickgroup_common_header").kernel_abi.ParamsTag = .stock_mlx;

        N: i32,
        C: i32,
        O: i32,
        iS: [NDIM]i32,
        wS: [NDIM]i32,
        oS: [NDIM]i32,
        str: [NDIM]i32,
        pad: [NDIM]i32,
        kdil: [NDIM]i32,
        idil: [NDIM]i32,
        in_strides: [NDIM + 2]i64,
        wt_strides: [NDIM + 2]i64,
        out_strides: [NDIM + 2]i64,
        groups: i32,
        flip: bool,

        const Self = @This();

        pub fn with_padded_channels(other: Self, pad_out: i32, pad_in: i32) Self {
            var p = other;
            for (0..NDIM + 1) |i| {
                p.in_strides[i] = @divTrunc(p.in_strides[i], p.C) * (p.C + pad_in);
                p.wt_strides[i] = @divTrunc(p.wt_strides[i], p.C) * (p.C + pad_in);
                p.out_strides[i] = @divTrunc(p.out_strides[i], p.O) * (p.O + pad_out);
            }
            p.in_strides[NDIM + 1] = 1;
            p.wt_strides[NDIM + 1] = 1;
            p.out_strides[NDIM + 1] = 1;
            p.C += pad_in;
            p.O += pad_out;
            return p;
        }
    };
}

pub const ImplicitGemmConv2DParams = extern struct {
    pub const qs_kernel_abi: @import("quickgroup_common_header").kernel_abi.ParamsTag = .stock_mlx;

    M: i32,
    N: i32,
    K: i32,
    gemm_k_iterations: i32,
    inp_jump_w: i32,
    inp_jump_h: i32,
    inp_jump_c: i32,
    tiles_n: i32,
    tiles_m: i32,
    swizzle_log: i32,
};

pub const ImplicitGemmConv3DParams = extern struct {
    pub const qs_kernel_abi: @import("quickgroup_common_header").kernel_abi.ParamsTag = .stock_mlx;

    M: i32,
    N: i32,
    K: i32,
    gemm_k_iterations: i32,
    inp_jump_w: i32,
    inp_jump_h: i32,
    inp_jump_d: i32,
    inp_jump_c: i32,
    tiles_n: i32,
    tiles_m: i32,
    swizzle_log: i32,
};

pub const Conv2DGeneralJumpParams = extern struct {
    pub const qs_kernel_abi: @import("quickgroup_common_header").kernel_abi.ParamsTag = .stock_mlx;

    f_wgt_jump_h: i32,
    f_wgt_jump_w: i32,
    f_out_jump_h: i32,
    f_out_jump_w: i32,
    adj_out_h: i32,
    adj_out_w: i32,
    adj_out_hw: i32,
    adj_implicit_m: i32,
};

pub const Conv2DGeneralBaseInfo = extern struct {
    pub const qs_kernel_abi: @import("quickgroup_common_header").kernel_abi.ParamsTag = .stock_mlx;

    weight_base: i32,
    weight_size: i32,
};

comptime {
    std.debug.assert(@sizeOf(MLXConvParams(1)) == 120);
    std.debug.assert(@offsetOf(MLXConvParams(1), "in_strides") == 40);
    std.debug.assert(@sizeOf(MLXConvParams(2)) == 176);
    std.debug.assert(@offsetOf(MLXConvParams(2), "in_strides") == 72);
    std.debug.assert(@sizeOf(MLXConvParams(3)) == 224);
    std.debug.assert(@offsetOf(MLXConvParams(3), "in_strides") == 96);
    std.debug.assert(@sizeOf(ImplicitGemmConv2DParams) == 40);
    std.debug.assert(@sizeOf(ImplicitGemmConv3DParams) == 44);
}

/// What stock reads from the MTLDevice.
pub const DeviceLimits = struct {
    max_buffer_length: u64,
    recommended_max_working_set_size: u64,
};

fn typeName(dt: FloatDType) []const u8 {
    return @tagName(dt);
}

fn dtypeOf(dt: FloatDType) ext.DType {
    return switch (dt) {
        .float32 => .float32,
        .float16 => .float16,
        .bfloat16 => .bfloat16,
    };
}

fn ceildiv(a: i32, b: i32) i32 {
    return @intCast(@divTrunc(@as(i64, a) + b - 1, b));
}

/// Stock's `safe_cast(x, "conv")`.
fn safeCast(x: anytype) ext.Error!i32 {
    return std.math.cast(i32, x) orelse ext.Error.InvalidShape;
}

/// The product of `factors` as stock's `int`.
fn product(factors: []const i32) ext.Error!i32 {
    var p: i64 = 1;
    for (factors) |f| p = std.math.mul(i64, p, f) catch return ext.Error.InvalidShape;
    return safeCast(p);
}

/// `max_unfold_rows` (conv.cpp:32-47).
pub fn max_unfold_rows(limits: DeviceLimits, row_bytes: u64, total_rows: i32) ext.Error!i32 {
    const total: u64 = @intCast(total_rows);
    const max_rows = if (row_bytes == 0) total else limits.max_buffer_length / row_bytes;
    if (max_rows == 0) return ext.Error.OutOfMemory;
    return @intCast(@min(max_rows, total));
}

/// `winograd_padded_size` (conv.cpp:49-54).
pub fn winograd_padded_size(p: MLXConvParams(2)) ext.Error![2]i32 {
    return .{
        try safeCast(@as(i64, 6) * ceildiv(p.oS[0], 6) + 2),
        try safeCast(@as(i64, 6) * ceildiv(p.oS[1], 6) + 2),
    };
}

/// `winograd_batch_step` (conv.cpp:57-108): the batch rows per winograd pass, 0 to not use winograd.
pub fn winograd_batch_step(limits: DeviceLimits, itemsize: u64, p: MLXConvParams(2)) ext.Error!i32 {
    const padded = try winograd_padded_size(p);
    const tiles_per_n: u64 = @intCast(@as(i64, ceildiv(p.oS[0], 6)) * ceildiv(p.oS[1], 6));
    const n: u64 = @intCast(p.N);
    const c: u64 = @intCast(p.C);
    const o: u64 = @intCast(p.O);
    const limit = limits.recommended_max_working_set_size / 4 * 3;
    const filt_bytes = 64 * c * o * itemsize;
    const io_bytes = itemsize * (n * @as(u64, @intCast(p.iS[0])) * @as(u64, @intCast(p.iS[1])) * c +
        n * @as(u64, @intCast(p.oS[0])) * @as(u64, @intCast(p.oS[1])) * o);
    const used = io_bytes + filt_bytes;
    const budget = if (limit > used) limit - used else 0;
    const bytes_per_n = @as(u64, @intCast(padded[0])) * @as(u64, @intCast(padded[1])) * c * itemsize +
        64 * tiles_per_n * (c + o) * itemsize;
    const safe_n = @min(budget / bytes_per_n, n);
    // A pass with too few GEMM rows is slower than the implicit GEMM.
    const min_rows_per_tile = 32;
    if (safe_n < n and safe_n * tiles_per_n < min_rows_per_tile) return 0;
    return @intCast(safe_n);
}

pub const ImplicitGemm2D = struct {
    dtype: FloatDType,
    kernel_name: KernelName,
    conv_params: MLXConvParams(2),
    gemm_params: ImplicitGemmConv2DParams,
    grid: [3]u32,
    group: [3]u32,
};

/// `implicit_gemm_conv_2D_gpu` (conv.cpp:312-436).
pub fn implicit_gemm_conv_2D_gpu(dt: FloatDType, p: MLXConvParams(2)) ext.Error!ImplicitGemm2D {
    const C_per_group = @divTrunc(p.C, p.groups);
    const O_per_group = @divTrunc(p.O, p.groups);
    const implicit_M = try product(&.{ p.N, p.oS[0], p.oS[1] });
    const implicit_N = O_per_group;
    const implicit_K = try product(&.{ p.wS[0], p.wS[1], C_per_group });

    var wm: i32 = 2;
    var wn: i32 = 2;
    var bm: i32 = if (implicit_M >= 8192 and C_per_group >= 64) 64 else 32;
    var bn: i32 = if (bm == 64 or implicit_N >= 64) 64 else 32;
    const bk: i32 = 16;
    if (implicit_N <= 16) {
        bn = 8;
        wm = 4;
        wn = 1;
    }
    // The 8 channel loader reads one row per thread, so it needs bm = 64.
    if (C_per_group == 8) bm = 64;

    const tn = ceildiv(implicit_N, bn);
    const tm = ceildiv(implicit_M, bm);

    var n_channel_specialization: i32 = 0;
    var gemm_k_iters = try product(&.{ p.wS[0], p.wS[1], ceildiv(C_per_group, bk) });
    if (C_per_group <= 2) {
        gemm_k_iters = ceildiv(implicit_K, bk);
        n_channel_specialization = C_per_group;
    } else if (C_per_group <= 4) {
        gemm_k_iters = ceildiv(try product(&.{ p.wS[0], p.wS[1], 4 }), bk);
        n_channel_specialization = C_per_group;
    } else if (C_per_group == 8) {
        gemm_k_iters = ceildiv(try product(&.{ p.wS[0], p.wS[1], 8 }), bk);
        n_channel_specialization = 8;
    }
    const small_filter = n_channel_specialization == 0 and p.wS[0] <= 16 and p.wS[1] <= 16;

    const jumps = try inpJumps2D(p, bk);
    const filter: u8 = if (small_filter) 's' else 'l';
    const base_fmt = "implicit_gemm_conv_2d_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_channel_";
    return .{
        .dtype = dt,
        .kernel_name = if (n_channel_specialization != 0)
            KernelName.print(base_fmt ++ "{d}_filter_{c}", .{ typeName(dt), bm, bn, bk, wm, wn, n_channel_specialization, filter })
        else
            KernelName.print(base_fmt ++ "l_filter_{c}", .{ typeName(dt), bm, bn, bk, wm, wn, filter }),
        .conv_params = p,
        .gemm_params = .{
            .M = implicit_M,
            .N = implicit_N,
            .K = implicit_K,
            .gemm_k_iterations = gemm_k_iters,
            .inp_jump_w = jumps[0],
            .inp_jump_h = jumps[1],
            .inp_jump_c = jumps[2],
            .tiles_n = tn,
            .tiles_m = tm,
            .swizzle_log = 0,
        },
        .grid = .{ @intCast(tn), @intCast(tm), @intCast(p.groups) },
        .group = .{ 32, @intCast(wn), @intCast(wm) },
    };
}

/// The input pointer jumps {w, h, c} shared by conv.cpp:368-376 and :553-561.
fn inpJumps2D(p: MLXConvParams(2), bk: i32) ext.Error![3]i32 {
    const sign: i64 = if (p.flip) -1 else 1;
    const ijw: i64 = try safeCast(p.in_strides[2] * p.kdil[1]);
    const ijh: i64 = try safeCast(p.in_strides[1] * p.kdil[0]);
    return .{
        try safeCast(sign * ijw),
        try safeCast(sign * (ijh - (p.wS[1] - 1) * ijw)),
        try safeCast(bk - sign * (p.wS[0] - 1) * ijh - sign * (p.wS[1] - 1) * ijw),
    };
}

/// setBytes takes at most 4 KiB, which is 512 entries.
const MAX_BASE_INFO = 512;

pub const BaseInfo = struct {
    items: [MAX_BASE_INFO]Conv2DGeneralBaseInfo = undefined,
    len: usize = 0,

    /// conv.cpp:502-540, one axis.
    fn init(p: MLXConvParams(2), axis: usize, f_out_jump: i32, f_wgt_jump: i32) ext.Error!BaseInfo {
        // MLX binds these with setBytes, whose limit Metal sets.
        if (f_out_jump > MAX_BASE_INFO) return ext.Error.UnsupportedOperation;
        var b: BaseInfo = .{ .len = @intCast(f_out_jump) };
        const jump: i64 = if (p.flip) -@as(i64, p.kdil[axis]) else p.kdil[axis];
        const first: i64 = if (p.flip) (@as(i64, p.wS[axis]) - 1) * p.kdil[axis] else 0;
        for (b.items[0..b.len], 0..) |*item, i| {
            var loop = @as(i64, @intCast(i)) * p.str[axis] - p.pad[axis] + first;
            var base: i32 = 0;
            while (base < p.wS[axis] and @rem(loop, p.idil[axis]) != 0) {
                base += 1;
                loop += jump;
            }
            item.* = .{ .weight_base = base, .weight_size = ceildiv(p.wS[axis] - base, f_wgt_jump) };
        }
        return b;
    }
};

pub const ImplicitGemm2DGeneral = struct {
    dtype: FloatDType,
    kernel_name: KernelName,
    conv_params: MLXConvParams(2),
    gemm_params: ImplicitGemmConv2DParams,
    jump_params: Conv2DGeneralJumpParams,
    base_h: BaseInfo,
    base_w: BaseInfo,
    align_C: bool,
    grid: [3]u32,
    group: [3]u32,
};

fn lcmOver(a: i32, b: i32) i32 {
    const g = std.math.gcd(@as(u32, @intCast(a)), @as(u32, @intCast(b)));
    return @intCast(@as(u32, @intCast(a)) / g);
}

/// `implicit_gemm_conv_2D_general_gpu` (conv.cpp:438-633).
pub fn implicit_gemm_conv_2D_general_gpu(dt: FloatDType, p: MLXConvParams(2)) ext.Error!ImplicitGemm2DGeneral {
    const implicit_M = try product(&.{ p.N, p.oS[0], p.oS[1] });
    const implicit_N = p.O;
    const implicit_K = try product(&.{ p.wS[0], p.wS[1], p.C });
    const wm: i32 = 2;
    const wn: i32 = 2;

    // lcm(idil, x) / x is idil / gcd(idil, x).
    const f_wgt_jump_h = lcmOver(p.idil[0], p.kdil[0]);
    const f_wgt_jump_w = lcmOver(p.idil[1], p.kdil[1]);
    const f_out_jump_h = lcmOver(p.idil[0], p.str[0]);
    const f_out_jump_w = lcmOver(p.idil[1], p.str[1]);
    const adj_out_h = ceildiv(p.oS[0], f_out_jump_h);
    const adj_out_w = ceildiv(p.oS[1], f_out_jump_w);
    const adj_out_hw = try product(&.{ adj_out_h, adj_out_w });
    const adj_implicit_m = try product(&.{ p.N, adj_out_hw });

    const bm: i32 = if (adj_implicit_m >= 8192 and p.C >= 64) 64 else 32;
    const bn: i32 = if (bm == 64 and implicit_N >= 64) 64 else 32;
    const bk: i32 = 16;
    const tn = ceildiv(implicit_N, bn);
    const tm = ceildiv(adj_implicit_m, bm);
    const jumps = try inpJumps2D(p, bk);
    return .{
        .dtype = dt,
        .kernel_name = KernelName.print("implicit_gemm_conv_2d_general_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}", .{ typeName(dt), bm, bn, bk, wm, wn }),
        .conv_params = p,
        .gemm_params = .{
            .M = implicit_M,
            .N = implicit_N,
            .K = implicit_K,
            .gemm_k_iterations = ceildiv(p.C, bk),
            .inp_jump_w = jumps[0],
            .inp_jump_h = jumps[1],
            .inp_jump_c = jumps[2],
            .tiles_n = tn,
            .tiles_m = tm,
            .swizzle_log = 0,
        },
        .jump_params = .{
            .f_wgt_jump_h = f_wgt_jump_h,
            .f_wgt_jump_w = f_wgt_jump_w,
            .f_out_jump_h = f_out_jump_h,
            .f_out_jump_w = f_out_jump_w,
            .adj_out_h = adj_out_h,
            .adj_out_w = adj_out_w,
            .adj_out_hw = adj_out_hw,
            .adj_implicit_m = adj_implicit_m,
        },
        .base_h = try .init(p, 0, f_out_jump_h, f_wgt_jump_h),
        .base_w = try .init(p, 1, f_out_jump_w, f_wgt_jump_w),
        .align_C = @rem(p.C, bk) == 0,
        .grid = .{ @intCast(tn), @intCast(tm), @intCast(try product(&.{ f_out_jump_h, f_out_jump_w })) },
        .group = .{ 32, @intCast(wn), @intCast(wm) },
    };
}

pub const ImplicitGemm3D = struct {
    dtype: FloatDType,
    kernel_name: KernelName,
    conv_params: MLXConvParams(3),
    gemm_params: ImplicitGemmConv3DParams,
    grid: [3]u32,
    group: [3]u32,
};

/// `implicit_gemm_conv_3D_gpu` (conv.cpp:635-755).
pub fn implicit_gemm_conv_3D_gpu(dt: FloatDType, p: MLXConvParams(3)) ext.Error!ImplicitGemm3D {
    const C_per_group = @divTrunc(p.C, p.groups);
    const implicit_M = try product(&.{ p.N, p.oS[0], p.oS[1], p.oS[2] });
    const implicit_N = @divTrunc(p.O, p.groups);
    const implicit_K = try product(&.{ p.wS[0], p.wS[1], p.wS[2], C_per_group });

    var wm: i32 = 2;
    var wn: i32 = 2;
    const bm: i32 = if (implicit_M >= 8192 and C_per_group >= 64) 64 else 32;
    var bn: i32 = if (bm == 64 or implicit_N >= 64) 64 else 32;
    const bk: i32 = 16;
    if (implicit_N <= 16) {
        bn = 8;
        wm = 4;
        wn = 1;
    }
    const tn = ceildiv(implicit_N, bn);
    const tm = ceildiv(implicit_M, bm);
    const small_filter = p.wS[0] <= 16 and p.wS[1] <= 16 and p.wS[2] <= 16;

    const sign: i64 = if (p.flip) -1 else 1;
    const ijw: i64 = try safeCast(p.in_strides[3] * p.kdil[2]);
    const ijh: i64 = try safeCast(p.in_strides[2] * p.kdil[1]);
    const ijd: i64 = try safeCast(p.in_strides[1] * p.kdil[0]);
    const kd: i64 = p.wS[0] - 1;
    const kh: i64 = p.wS[1] - 1;
    const kw: i64 = p.wS[2] - 1;
    return .{
        .dtype = dt,
        .kernel_name = KernelName.print("implicit_gemm_conv_3d_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_filter_{c}", .{
            typeName(dt), bm, bn, bk, wm, wn, @as(u8, if (small_filter) 's' else 'l'),
        }),
        .conv_params = p,
        .gemm_params = .{
            .M = implicit_M,
            .N = implicit_N,
            .K = implicit_K,
            .gemm_k_iterations = try product(&.{ p.wS[0], p.wS[1], p.wS[2], ceildiv(C_per_group, bk) }),
            .inp_jump_w = try safeCast(sign * ijw),
            .inp_jump_h = try safeCast(sign * (ijh - kw * ijw)),
            .inp_jump_d = try safeCast(sign * (ijd - kh * ijh - kw * ijw)),
            .inp_jump_c = try safeCast(bk - sign * kd * ijd - sign * kh * ijh - sign * kw * ijw),
            .tiles_n = tn,
            .tiles_m = tm,
            .swizzle_log = 0,
        },
        .grid = .{ @intCast(tn), @intCast(tm), @intCast(p.groups) },
        .group = .{ 32, @intCast(wn), @intCast(wm) },
    };
}

/// `explicit_gemm_conv_ND_gpu` and `explicit_gemm_conv_group_ND_gpu` (conv.cpp:110-310): unfold the
/// input into rows, then one GEMM (per group).
pub fn ExplicitGemm(comptime NDIM: usize) type {
    return struct {
        dtype: FloatDType,
        kernel_name: KernelName,
        conv_params: MLXConvParams(NDIM),
        implicit_M: i32,
        /// Per group.
        implicit_K: i32,
        /// Per group.
        implicit_N: i32,
        kernel_size: i32,

        const Self = @This();

        pub fn init(dt: FloatDType, p: MLXConvParams(NDIM)) ext.Error!Self {
            var m: [NDIM + 1]i32 = undefined;
            m[0] = p.N;
            m[1..].* = p.oS;
            const kernel_size = try product(&p.wS);
            return .{
                .dtype = dt,
                .kernel_name = if (p.groups > 1)
                    KernelName.print("naive_unfold_transpose_nd_{s}_{d}", .{ typeName(dt), NDIM })
                else
                    KernelName.print("naive_unfold_nd_{s}_{d}", .{ typeName(dt), NDIM }),
                .conv_params = p,
                .implicit_M = try product(&m),
                .implicit_K = try product(&.{ kernel_size, @divTrunc(p.C, p.groups) }),
                .implicit_N = @divTrunc(p.O, p.groups),
                .kernel_size = kernel_size,
            };
        }

        /// Columns of the unfolded input, all groups.
        pub fn unfoldCols(self: Self) ext.Error!i32 {
            return product(&.{ self.implicit_K, self.conv_params.groups });
        }

        /// conv.cpp:166-178 and :271-282.
        pub fn encodeUnfold(self: *const Self, ctx: *root.Context, enc: *ext.Encoder, row_offset: i32, tile_rows: i32, in: ext.Tensor, out: ext.Tensor) ext.Error!void {
            const cols = try self.unfoldCols();
            const b = try bindInOut(ctx, enc, self.dtype, &self.kernel_name, in, out, .{
                .in = elemsOf(&.{ self.conv_params.N, self.conv_params.C }) * elemsOf(&self.conv_params.iS),
                .out = elemsOf(&.{ tile_rows, cols }),
            });
            try enc.setValue(MLXConvParams(NDIM), &self.conv_params, 2);
            try enc.setValue(i32, &row_offset, 3);
            const c: u32 = @intCast(self.conv_params.C);
            const tgp_x: u32 = 32 * ((@min(c, 64) + 31) / 32);
            const tgp_y = 256 / tgp_x;
            const grid = [3]u32{ c, @intCast(self.kernel_size), @intCast(tile_rows) };
            try enc.launchThreads(b.v.ticket(), grid, .{ @min(tgp_x, grid[0]), @min(tgp_y, grid[1]), 1 });
        }
    };
}

pub const Depthwise1D = struct {
    dtype: FloatDType,
    kernel_name: KernelName,
    large: bool,
    elems: stock_contract.InWtOutElems,
    strides: [3]i64,
    kernel: i32,
    length: i32,
    padding: i32,
    flip: bool,
    grid: [3]u32,
};

pub const Route1D = union(enum) {
    depthwise_1d: Depthwise1D,
    /// Handed to `dispatch_conv_2D_gpu` with a second spatial axis of 1.
    as_2d: MLXConvParams(2),
    explicit: ExplicitGemm(1),
};

/// `conv_1D_gpu` (conv.cpp:1519-1625) and `depthwise_conv_1D_gpu` (:1469-1517). The input is
/// row contiguous, so its data size is its size.
pub fn dispatch_conv_1D(dt: FloatDType, p: MLXConvParams(1)) ext.Error!Route1D {
    const is_idil_one = p.idil[0] == 1;
    const K = p.wS[0];
    // A kernel longer than the output is faster with the grouped GEMM.
    if (is_idil_one and p.groups == p.C and p.groups == p.O and p.str[0] == 1 and p.kdil[0] == 1 and
        ((p.pad[0] == 0 and !p.flip) or K <= p.oS[0]))
    {
        const in_size = @as(i64, p.N) * p.iS[0] * p.C;
        const out_size = @as(i64, p.N) * p.oS[0] * p.O;
        const large = in_size > std.math.maxInt(i32) or out_size > std.math.maxInt(i32);
        return .{ .depthwise_1d = .{
            .dtype = dt,
            .kernel_name = KernelName.print("depthwise_conv_1d_{s}{s}", .{ typeName(dt), if (large) "_large" else "" }),
            .large = large,
            .elems = convElems(&p),
            .strides = p.in_strides,
            .kernel = K,
            .length = p.iS[0],
            .padding = p.pad[0],
            .flip = p.flip,
            .grid = .{ @intCast(p.C), @intCast(p.oS[0]), @intCast(p.N) },
        } };
    }
    const C_per_group = @divTrunc(p.C, p.groups);
    const O_per_group = @divTrunc(p.O, p.groups);
    if (is_idil_one and (C_per_group <= 4 or C_per_group == 8 or @rem(C_per_group, 16) == 0) and
        (O_per_group <= 16 or @rem(O_per_group, 16) == 0))
    {
        return .{ .as_2d = .{
            .N = p.N,
            .C = p.C,
            .O = p.O,
            .iS = .{ p.iS[0], 1 },
            .wS = .{ p.wS[0], 1 },
            .oS = .{ p.oS[0], 1 },
            .str = .{ p.str[0], 1 },
            .pad = .{ p.pad[0], 0 },
            .kdil = .{ p.kdil[0], 1 },
            .idil = .{ p.idil[0], 1 },
            .in_strides = .{ p.in_strides[0], p.in_strides[1], 0, p.in_strides[2] },
            .wt_strides = .{ p.wt_strides[0], p.wt_strides[1], 0, p.wt_strides[2] },
            .out_strides = .{ p.out_strides[0], p.out_strides[1], 0, p.out_strides[2] },
            .groups = p.groups,
            .flip = p.flip,
        } };
    }
    return .{ .explicit = try .init(dt, p) };
}

pub const Depthwise2D = struct {
    dtype: FloatDType,
    conv_params: MLXConvParams(2),

    const tc = 8;
    const tw = 8;
    const th = 4;

    pub fn kernelName(self: Depthwise2D) KernelName {
        return KernelName.print("depthwise_conv_2d_{s}", .{typeName(self.dtype)});
    }

    pub fn grid(self: Depthwise2D) ext.Error![3]u32 {
        const p = &self.conv_params;
        return .{
            @intCast(@divTrunc(p.C, tc)),
            @intCast(ceildiv(p.oS[1], tw)),
            @intCast(try product(&.{ ceildiv(p.oS[0], th), p.N })),
        };
    }
};

pub const Route2D = union(enum) {
    explicit: ExplicitGemm(2),
    depthwise_2d: Depthwise2D,
    implicit: ImplicitGemm2D,
    general: ImplicitGemm2DGeneral,
    /// Batch rows per pass.
    winograd: i32,
    /// `pad_in_channels_conv_2D_gpu`: channels to add to the input and the weight.
    pad_in_channels: struct { extra_c: i32, inner: ImplicitGemm2D },
};

/// `dispatch_conv_2D_gpu` (conv.cpp:1399-1467).
pub fn dispatch_conv_2D(dt: FloatDType, p: MLXConvParams(2), limits: DeviceLimits) ext.Error!Route2D {
    const is_stride_one = p.str[0] == 1 and p.str[1] == 1;
    const is_kdil_one = p.kdil[0] == 1 and p.kdil[1] == 1;
    const is_idil_one = p.idil[0] == 1 and p.idil[1] == 1;

    if (p.groups > 1) {
        const C_per_group = @divTrunc(p.C, p.groups);
        const O_per_group = @divTrunc(p.O, p.groups);
        if (!is_idil_one) return .{ .explicit = try .init(dt, p) };
        if (C_per_group == 1 and O_per_group == 1 and is_kdil_one and p.wS[0] <= 7 and p.wS[1] <= 7 and
            p.str[0] <= 2 and p.str[1] <= 2 and p.wt_strides[1] == p.wS[1] and @rem(p.C, 8) == 0 and p.C == p.O)
        {
            return .{ .depthwise_2d = .{ .dtype = dt, .conv_params = p } };
        }
        if ((C_per_group <= 4 or C_per_group == 8 or @rem(C_per_group, 16) == 0) and
            (O_per_group <= 16 or @rem(O_per_group, 16) == 0))
        {
            return .{ .implicit = try implicit_gemm_conv_2D_gpu(dt, p) };
        }
        return .{ .explicit = try .init(dt, p) };
    }

    const inp_large = @as(i64, p.N) * p.iS[0] * p.iS[1] >= 4096;
    const channels_large = @as(i64, p.C) + p.O >= 256;
    const out_large = @as(i64, p.N) * p.oS[0] * p.oS[1] >= 256;
    if (!p.flip and is_stride_one and is_kdil_one and is_idil_one and p.wS[0] == 3 and p.wS[1] == 3 and
        @rem(p.C, 32) == 0 and @rem(p.O, 32) == 0 and inp_large and channels_large)
    {
        const n_step = try winograd_batch_step(limits, if (dt == .float32) 4 else 2, p);
        if (n_step > 0) return .{ .winograd = n_step };
    }

    const out_channels_aligned = p.O <= 16 or @rem(p.O, 16) == 0;
    const specialized_channels = (p.C <= 4 or @rem(p.C, 16) == 0) and out_channels_aligned;
    if (is_idil_one and is_stride_one and out_large and !specialized_channels and out_channels_aligned and
        @as(i64, p.wS[0]) * p.wS[1] >= 9)
    {
        const extra_c = ceildiv(p.C, 16) * 16 - p.C;
        return .{ .pad_in_channels = .{
            .extra_c = extra_c,
            .inner = try implicit_gemm_conv_2D_gpu(dt, p.with_padded_channels(0, extra_c)),
        } };
    }
    if (is_idil_one and specialized_channels) return .{ .implicit = try implicit_gemm_conv_2D_gpu(dt, p) };
    if ((@rem(p.C, 16) == 0 and @rem(p.O, 16) == 0) or out_large) {
        return .{ .general = try implicit_gemm_conv_2D_general_gpu(dt, p) };
    }
    return .{ .explicit = try .init(dt, p) };
}

pub const Route3D = union(enum) {
    explicit: ExplicitGemm(3),
    implicit: ImplicitGemm3D,
    /// `pad_and_slice_conv_3D_gpu`: channels to add before, and the output channels to drop after.
    pad_and_slice: struct { extra_c: i32, extra_o: i32, inner: ImplicitGemm3D },
    /// `small_kd_conv_3D_gpu`: one 2-D convolution per kernel depth, summed.
    small_kd,
    /// `stride_two_conv_transpose_3D_gpu`: eight GEMMs, one per kernel position.
    stride_two_transpose,
};

/// `is_stride_two_conv_transpose_3D` (conv.cpp:923-934).
fn is_stride_two_conv_transpose_3D(p: MLXConvParams(3)) bool {
    if (p.groups != 1 or !p.flip) return false;
    for (0..3) |i| {
        if (p.str[i] != 1 or p.idil[i] != 2 or p.kdil[i] != 1 or p.wS[i] != 2 or p.pad[i] != 1 or
            @as(i64, p.oS[i]) != 2 * @as(i64, p.iS[i])) return false;
    }
    return true;
}

/// `dispatch_conv_3D_gpu` (conv.cpp:1021-1084).
pub fn dispatch_conv_3D(dt: FloatDType, p: MLXConvParams(3)) ext.Error!Route3D {
    const is_idil_one = p.idil[0] == 1 and p.idil[1] == 1 and p.idil[2] == 1;
    const C_per_group = @divTrunc(p.C, p.groups);
    const O_per_group = @divTrunc(p.O, p.groups);
    const mod16_channels = @rem(C_per_group, 16) == 0 and (O_per_group <= 16 or @rem(O_per_group, 16) == 0);
    if (is_idil_one and !mod16_channels and p.groups == 1) {
        const extra_c = ceildiv(p.C, 16) * 16 - p.C;
        const extra_o = ceildiv(p.O, 16) * 16 - p.O;
        return .{ .pad_and_slice = .{
            .extra_c = extra_c,
            .extra_o = extra_o,
            .inner = try implicit_gemm_conv_3D_gpu(dt, p.with_padded_channels(extra_o, extra_c)),
        } };
    }
    if (is_stride_two_conv_transpose_3D(p)) return .stride_two_transpose;
    const kSmallKdLimit3D = 7;
    if (is_idil_one and mod16_channels and p.groups == 1 and p.N == 1 and p.wS[0] <= kSmallKdLimit3D and
        p.str[0] == 1 and p.kdil[0] == 1 and p.oS[0] == p.iS[0] - p.wS[0] + 1) return .small_kd;
    if (is_idil_one and mod16_channels) return .{ .implicit = try implicit_gemm_conv_3D_gpu(dt, p) };
    return .{ .explicit = try .init(dt, p) };
}

// ── Encoding ────────────────────────────────────────────────────────────────

fn elemsOf(dims: []const i32) u64 {
    var n: u64 = 1;
    for (dims) |d| n *|= @intCast(d);
    return n;
}

fn convElems(p: anytype) stock_contract.InWtOutElems {
    return .{
        .in = elemsOf(&.{ p.N, p.C }) *| elemsOf(&p.iS),
        .wt = elemsOf(&.{ p.O, @divTrunc(p.C, p.groups) }) *| elemsOf(&p.wS),
        .out = elemsOf(&.{ p.N, p.O }) *| elemsOf(&p.oS),
    };
}

/// The block sizes MLX instantiates: bm, bn, wm, wn (steel_conv.metal:47-56).
const blocks = [_][]const u8{
    "_bm32_bn8_bk16_wm4_wn1",  "_bm64_bn8_bk16_wm4_wn1",
    "_bm32_bn32_bk16_wm2_wn2", "_bm32_bn64_bk16_wm2_wn2",
    "_bm64_bn32_bk16_wm2_wn2", "_bm64_bn64_bk16_wm2_wn2",
};

const Unit = enum { conv, steel_conv, steel_conv_general, steel_conv_3d };

fn blockNames(comptime prefix: []const u8, comptime dt: []const u8, comptime suffixes: []const []const u8) []const [:0]const u8 {
    comptime {
        @setEvalBranchQuota(100_000);
        var names: []const [:0]const u8 = &.{};
        for (blocks) |b| {
            for (suffixes) |x| names = names ++ &[_][:0]const u8{std.fmt.comptimePrint("{s}{s}{s}{s}", .{ prefix, dt, b, x })};
        }
        return names;
    }
}

fn convNames(comptime unit: Unit, comptime dt: []const u8) []const [:0]const u8 {
    return switch (unit) {
        .conv => &.{ "depthwise_conv_1d_" ++ dt, "depthwise_conv_1d_" ++ dt ++ "_large", "depthwise_conv_2d_" ++ dt },
        .steel_conv => blockNames("implicit_gemm_conv_2d_", dt, &.{
            "_channel_l_filter_s", "_channel_l_filter_l", "_channel_1_filter_l", "_channel_2_filter_l",
            "_channel_3_filter_l", "_channel_4_filter_l", "_channel_8_filter_l",
        }),
        .steel_conv_general => blockNames("implicit_gemm_conv_2d_general_", dt, &.{""}),
        .steel_conv_3d => blockNames("implicit_gemm_conv_3d_", dt, &.{ "_filter_s", "_filter_l" }),
    };
}

fn bindInWtOut(comptime unit: Unit, ctx: *root.Context, enc: *ext.Encoder, dt: FloatDType, name: *const KernelName, fc: *const root.FnConstants, in: ext.Tensor, wt: ext.Tensor, out: ext.Tensor, elems: stock_contract.InWtOutElems) ext.Error!stock_contract.Bound(stock_contract.InWtOutElems) {
    switch (dt) {
        inline else => |t| {
            return try stock_contract.bindInWtOut(comptime dtypeOf(t), comptime convNames(unit, @tagName(t)), ctx, enc, .{
                .unit = switch (unit) {
                    .conv => .kg_ops_conv_mlx,
                    .steel_conv => .kg_ops_steel_conv_mlx,
                    .steel_conv_general => .kg_ops_steel_conv_general_mlx,
                    .steel_conv_3d => .kg_ops_mlx_steel_conv_3d,
                },
                .name = name.sliceZ(),
                .fc = fc,
            }, in, wt, out, elems);
        },
    }
}

fn bindInOut(ctx: *root.Context, enc: *ext.Encoder, dt: FloatDType, name: *const KernelName, in: ext.Tensor, out: ext.Tensor, elems: stock_contract.InOutElems) ext.Error!stock_contract.Bound(stock_contract.InOutElems) {
    switch (dt) {
        inline else => |t| {
            const tn = @tagName(t);
            const q = comptime dtypeOf(t);
            return try stock_contract.bindInOut(q, q, comptime &.{
                "naive_unfold_nd_" ++ tn ++ "_1",                      "naive_unfold_nd_" ++ tn ++ "_2",                     "naive_unfold_nd_" ++ tn ++ "_3",
                "naive_unfold_transpose_nd_" ++ tn ++ "_1",            "naive_unfold_transpose_nd_" ++ tn ++ "_2",           "naive_unfold_transpose_nd_" ++ tn ++ "_3",
                "winograd_conv_2d_weight_transform_" ++ tn ++ "_bc32", "winograd_conv_2d_input_transform_" ++ tn ++ "_bc32", "winograd_conv_2d_output_transform_" ++ tn ++ "_bo32",
            }, ctx, enc, .{ .unit = .kg_ops_conv_mlx, .name = name.sliceZ() }, in, out, elems);
        },
    }
}

pub fn encodeImplicit2D(ctx: *root.Context, enc: *ext.Encoder, d: *const ImplicitGemm2D, in: ext.Tensor, wt: ext.Tensor, out: ext.Tensor) ext.Error!void {
    const b = try bindInWtOut(.steel_conv, ctx, enc, d.dtype, &d.kernel_name, &.none, in, wt, out, convElems(&d.conv_params));
    try enc.setValue(MLXConvParams(2), &d.conv_params, 3);
    try enc.setValue(ImplicitGemmConv2DParams, &d.gemm_params, 4);
    try enc.launchThreadgroups(b.v.ticket(), d.grid, d.group);
}

pub fn encodeGeneral2D(ctx: *root.Context, enc: *ext.Encoder, d: *const ImplicitGemm2DGeneral, in: ext.Tensor, wt: ext.Tensor, out: ext.Tensor) ext.Error!void {
    var fc: root.FnConstants = .{};
    try fc.putBool(200, d.align_C);
    const b = try bindInWtOut(.steel_conv_general, ctx, enc, d.dtype, &d.kernel_name, &fc, in, wt, out, convElems(&d.conv_params));
    try enc.setValue(MLXConvParams(2), &d.conv_params, 3);
    try enc.setValue(ImplicitGemmConv2DParams, &d.gemm_params, 4);
    try enc.setValue(Conv2DGeneralJumpParams, &d.jump_params, 5);
    try enc.setBytes(&d.base_h.items, d.base_h.len * @sizeOf(Conv2DGeneralBaseInfo), 6);
    try enc.setBytes(&d.base_w.items, d.base_w.len * @sizeOf(Conv2DGeneralBaseInfo), 7);
    try enc.launchThreadgroups(b.v.ticket(), d.grid, d.group);
}

pub fn encodeImplicit3D(ctx: *root.Context, enc: *ext.Encoder, d: *const ImplicitGemm3D, in: ext.Tensor, wt: ext.Tensor, out: ext.Tensor) ext.Error!void {
    const b = try bindInWtOut(.steel_conv_3d, ctx, enc, d.dtype, &d.kernel_name, &.none, in, wt, out, convElems(&d.conv_params));
    try enc.setValue(MLXConvParams(3), &d.conv_params, 3);
    try enc.setValue(ImplicitGemmConv3DParams, &d.gemm_params, 4);
    try enc.launchThreadgroups(b.v.ticket(), d.grid, d.group);
}

pub fn encodeDepthwise1D(ctx: *root.Context, enc: *ext.Encoder, d: *const Depthwise1D, in: ext.Tensor, wt: ext.Tensor, out: ext.Tensor) ext.Error!void {
    const b = try bindInWtOut(.conv, ctx, enc, d.dtype, &d.kernel_name, &.none, in, wt, out, d.elems);
    if (d.large) {
        try enc.setValue([3]i64, &d.strides, 3);
    } else {
        const strides = [3]i32{ try safeCast(d.strides[0]), try safeCast(d.strides[1]), try safeCast(d.strides[2]) };
        try enc.setValue([3]i32, &strides, 3);
    }
    try enc.setValue(i32, &d.kernel, 4);
    try enc.setValue(i32, &d.length, 5);
    try enc.setValue(i32, &d.padding, 6);
    try enc.setValue(bool, &d.flip, 7);
    try enc.launchThreads(b.v.ticket(), d.grid, stock_binary.get_block_dims_common(d.grid[0], d.grid[1], d.grid[2], 10));
}

/// `depthwise_conv_2D_gpu` (conv.cpp:1301-1364).
pub fn encodeDepthwise2D(ctx: *root.Context, enc: *ext.Encoder, d: *const Depthwise2D, in: ext.Tensor, wt: ext.Tensor, out: ext.Tensor) ext.Error!void {
    const p = &d.conv_params;
    var fc: root.FnConstants = .{};
    try fc.putInt32(0, p.wS[0]);
    try fc.putInt32(1, p.wS[1]);
    try fc.putInt32(10, p.str[0]);
    try fc.putInt32(11, p.str[1]);
    try fc.putInt32(100, Depthwise2D.th);
    try fc.putInt32(101, Depthwise2D.tw);
    try fc.putBool(200, p.flip);
    const name = d.kernelName();
    const b = try bindInWtOut(.conv, ctx, enc, d.dtype, &name, &fc, in, wt, out, convElems(&d.conv_params));
    try enc.setValue(MLXConvParams(2), p, 3);
    try enc.launchThreadgroups(b.v.ticket(), try d.grid(), .{ Depthwise2D.tc, Depthwise2D.tw, Depthwise2D.th });
}

/// The weight transform of `winograd_conv_2D_gpu` (conv.cpp:1103-1130). `wt` is [O, 3, 3, C].
pub fn encodeWinogradWeight(ctx: *root.Context, enc: *ext.Encoder, dt: FloatDType, C: i32, O: i32, wt: ext.Tensor, out: ext.Tensor) ext.Error!void {
    const name = KernelName.print("winograd_conv_2d_weight_transform_{s}_bc32", .{typeName(dt)});
    const b = try bindInOut(ctx, enc, dt, &name, wt, out, .{ .in = elemsOf(&.{ O, 9, C }), .out = elemsOf(&.{ 64, C, O }) });
    try enc.setValue(i32, &C, 2);
    try enc.setValue(i32, &O, 3);
    const bo = 4;
    try enc.launchThreadgroups(b.v.ticket(), .{ @intCast(@divTrunc(O, bo)), 1, 1 }, .{ 32, bo, 1 });
}

/// The input and output transforms of `winograd_conv_2D_gpu` (conv.cpp:1219-1298).
pub fn encodeWinogradIO(ctx: *root.Context, enc: *ext.Encoder, dt: FloatDType, step: enum { input, output }, p: *const MLXConvParams(2), in: ext.Tensor, out: ext.Tensor) ext.Error!void {
    const name = switch (step) {
        .input => KernelName.print("winograd_conv_2d_input_transform_{s}_bc32", .{typeName(dt)}),
        .output => KernelName.print("winograd_conv_2d_output_transform_{s}_bo32", .{typeName(dt)}),
    };
    const tiles = elemsOf(&.{ 64, p.N, ceildiv(p.oS[0], 6), ceildiv(p.oS[1], 6) });
    const b = try bindInOut(ctx, enc, dt, &name, in, out, switch (step) {
        .input => .{ .in = elemsOf(&.{ p.N, p.iS[0], p.iS[1], p.C }), .out = tiles * elemsOf(&.{p.C}) },
        .output => .{ .in = tiles * elemsOf(&.{p.O}), .out = elemsOf(&.{ p.N, p.oS[0], p.oS[1], p.O }) },
    });
    try enc.setValue(MLXConvParams(2), p, 2);
    try enc.launchThreadgroups(b.v.ticket(), .{ @intCast(ceildiv(p.oS[1], 6)), @intCast(ceildiv(p.oS[0], 6)), @intCast(p.N) }, .{ 32, 2, 2 });
}
