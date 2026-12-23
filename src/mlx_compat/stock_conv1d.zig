// SPDX-License-Identifier: Apache-2.0
//! Stock MLX 0.33.0 `conv_1D_gpu` decision tree, parameter layouts, and Metal kernel encoders
//! (`mlx/backend/metal/conv.cpp:1395-1597`).
//!
//! Covers every branch of Stock MLX 0.33.0 `conv_1D_gpu` with verbatim vendored Stock MLX kernels
//! compiled in `.mlx_stock` (`-fno-fast-math`):
//!   1. `depthwise_conv_1d_{type}{,_large}` (`qs_mlx_conv.metal`)
//!   2. `depthwise_conv_2d_{type}` (`qs_mlx_conv.metal`)
//!   3. `implicit_gemm_conv_2d_*` (`qs_mlx_steel_conv.metal`)
//!   4. `pad_in_channels_conv_2D_gpu` -> `implicit_gemm_conv_2d_*` (`qs_mlx_steel_conv.metal`)
//!   5. `implicit_gemm_conv_2d_general_*` (`qs_mlx_steel_conv_general.metal`)
//!   6. `explicit_gemm_conv_ND_gpu<2>` (`naive_unfold_nd_{type}_2` + `steel_matmul`)
//!   7. `explicit_gemm_conv_ND_gpu<1>` (`naive_unfold_nd_{type}_1` + `steel_matmul`)
//!   8. `explicit_gemm_conv_group_ND_gpu<1>` (`naive_unfold_transpose_nd_{type}_1` + `steel_matmul_regular`)

const std = @import("std");
const root = @import("../root.zig");
const stock_route = @import("stock_route.zig");

pub const FloatDType = stock_route.FloatDType;
pub const KernelName = stock_route.KernelName;

/// Exact ABI match to `MLXConvParams<1>` (`mlx/backend/metal/kernels/steel/conv/params.h`).
pub const MLXConvParams1 = extern struct {
    N: i32,
    C: i32,
    O: i32,
    iS: [1]i32,
    wS: [1]i32,
    oS: [1]i32,
    str: [1]i32,
    pad: [1]i32,
    kdil: [1]i32,
    idil: [1]i32,
    in_strides: [3]i64,
    wt_strides: [3]i64,
    out_strides: [3]i64,
    groups: i32,
    flip: bool,
};

comptime {
    std.debug.assert(@sizeOf(MLXConvParams1) == 120);
    std.debug.assert(@offsetOf(MLXConvParams1, "in_strides") == 40);
    std.debug.assert(@offsetOf(MLXConvParams1, "groups") == 112);
    std.debug.assert(@offsetOf(MLXConvParams1, "flip") == 116);
}

/// Exact ABI match to `MLXConvParams<2>` (`mlx/backend/metal/kernels/steel/conv/params.h`).
pub const MLXConvParams2 = extern struct {
    N: i32,
    C: i32,
    O: i32,
    iS: [2]i32,
    wS: [2]i32,
    oS: [2]i32,
    str: [2]i32,
    pad: [2]i32,
    kdil: [2]i32,
    idil: [2]i32,
    in_strides: [4]i64,
    wt_strides: [4]i64,
    out_strides: [4]i64,
    groups: i32,
    flip: bool,

    pub fn withPaddedInChannels(self: MLXConvParams2, pad_in: i32) MLXConvParams2 {
        var params = self;
        for (0..3) |i| {
            params.in_strides[i] = @divTrunc(params.in_strides[i], params.C) * (params.C + pad_in);
            params.wt_strides[i] = @divTrunc(params.wt_strides[i], params.C) * (params.C + pad_in);
        }
        params.in_strides[3] = 1;
        params.wt_strides[3] = 1;
        params.out_strides[3] = 1;
        params.C += pad_in;
        return params;
    }
};

comptime {
    std.debug.assert(@sizeOf(MLXConvParams2) == 176);
    std.debug.assert(@offsetOf(MLXConvParams2, "in_strides") == 72);
    std.debug.assert(@offsetOf(MLXConvParams2, "groups") == 168);
    std.debug.assert(@offsetOf(MLXConvParams2, "flip") == 172);
}

/// Exact ABI match to `mlx::steel::ImplicitGemmConv2DParams` (`steel/conv/params.h`).
pub const ImplicitGemmConv2DParams = extern struct {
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

comptime {
    std.debug.assert(@sizeOf(ImplicitGemmConv2DParams) == 40);
}

/// Exact ABI match to `mlx::steel::Conv2DGeneralJumpParams` (`steel/conv/params.h`).
pub const Conv2DGeneralJumpParams = extern struct {
    f_wgt_jump_h: i32,
    f_wgt_jump_w: i32,
    f_out_jump_h: i32,
    f_out_jump_w: i32,
    adj_out_h: i32,
    adj_out_w: i32,
    adj_out_hw: i32,
    adj_implicit_m: i32,
};

comptime {
    std.debug.assert(@sizeOf(Conv2DGeneralJumpParams) == 32);
}

/// Exact ABI match to `mlx::steel::Conv2DGeneralBaseInfo` (`steel/conv/params.h`).
pub const Conv2DGeneralBaseInfo = extern struct {
    weight_base: i32,
    weight_size: i32,
};

comptime {
    std.debug.assert(@sizeOf(Conv2DGeneralBaseInfo) == 8);
}

pub const Conv1dCall = struct {
    dtype: FloatDType,
    n: i32,
    l_in: i32,
    c_in: i32,
    c_out: i32,
    k_w: i32,
    l_out: i32,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
    in_strides: [3]i64,
    wt_strides: [3]i64,
    out_strides: [3]i64,
    in_elem_count: i64,
    out_elem_count: i64,
};

pub const Depthwise1dPlan = struct {
    large: bool,
    kernel_name: KernelName,
    strides_i32: [3]i32,
    strides_i64: [3]i64,
    k_w: i32,
    l_in: i32,
    padding: i32,
    grid: [3]u32,
    group_dims: [3]u32,
};

pub const Depthwise2dPlan = struct {
    kernel_name: KernelName,
    conv_params: MLXConvParams2,
    grid: [3]u32,
    group_dims: [3]u32,

    pub fn fnConstants(self: Depthwise2dPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        fc.putInt32(0, self.conv_params.wS[0]) catch unreachable; // ker_h
        fc.putInt32(1, self.conv_params.wS[1]) catch unreachable; // ker_w (= 1)
        fc.putInt32(10, self.conv_params.str[0]) catch unreachable; // str_h
        fc.putInt32(11, self.conv_params.str[1]) catch unreachable; // str_w (= 1)
        fc.putInt32(100, 4) catch unreachable; // tgp_h (= th = 4)
        fc.putInt32(101, 8) catch unreachable; // tgp_w (= tw = 8)
        fc.putBool(200, false) catch unreachable; // do_flip
        return fc;
    }
};

pub const Implicit2dPlan = struct {
    kernel_name: KernelName,
    conv_params: MLXConvParams2,
    gemm_params: ImplicitGemmConv2DParams,
    grid: [3]u32,
    group_dims: [3]u32,
};

pub const PadInChannels2dPlan = struct {
    extra_c: i32,
    inner: Implicit2dPlan,
};

pub const Implicit2dGeneralPlan = struct {
    kernel_name: KernelName,
    conv_params: MLXConvParams2,
    gemm_params: ImplicitGemmConv2DParams,
    jump_params: Conv2DGeneralJumpParams,
    base_h: Conv2DGeneralBaseInfo,
    base_w: Conv2DGeneralBaseInfo,
    align_c: bool,
    grid: [3]u32,
    group_dims: [3]u32,

    pub fn fnConstants(self: Implicit2dGeneralPlan) root.FnConstants {
        var fc: root.FnConstants = .{};
        fc.putBool(200, self.align_c) catch unreachable;
        return fc;
    }
};

pub const ExplicitNd2Plan = struct {
    unfold_kernel: KernelName,
    conv_params: MLXConvParams2,
    implicit_m: i32,
    implicit_n: i32,
    implicit_k: i32,
};

pub const ExplicitNd1Plan = struct {
    unfold_kernel: KernelName,
    conv_params: MLXConvParams1,
    implicit_m: i32,
    implicit_n: i32,
    implicit_k: i32,
};

pub const ExplicitGroupNd1Plan = struct {
    unfold_kernel: KernelName,
    conv_params: MLXConvParams1,
    implicit_m: i32,
    implicit_n: i32,
    implicit_k: i32,
    groups: i32,
    c_per_group: i32,
    o_per_group: i32,
};

pub const Conv1dRoute = union(enum) {
    depthwise_1d: Depthwise1dPlan,
    depthwise_2d: Depthwise2dPlan,
    implicit_2d: Implicit2dPlan,
    pad_in_channels_2d: PadInChannels2dPlan,
    implicit_2d_general: Implicit2dGeneralPlan,
    explicit_nd2: ExplicitNd2Plan,
    explicit_nd1: ExplicitNd1Plan,
    explicit_group_nd1: ExplicitGroupNd1Plan,
    invalid,
};

fn typeName(dt: FloatDType) []const u8 {
    return switch (dt) {
        .float32 => "float32",
        .float16 => "float16",
        .bfloat16 => "bfloat16",
    };
}

fn ceilDivI32(a: i32, b: i32) i32 {
    return @divTrunc(a + b - 1, b);
}

/// Exact port of `mlx::core::get_block_dims_common(dim0, dim1, dim2, 10)` (`mlx/backend/common/utils.cpp:124-154`).
pub fn getBlockDims(dim0: i32, dim1: i32, dim2: i32) [3]u32 {
    var pows = [3]u5{ 0, 0, 0 };
    var sum: u32 = 0;
    while (true) {
        const presum = sum;
        if (dim0 >= (@as(i64, 1) << (pows[0] + 1))) {
            pows[0] += 1;
            sum += 1;
        }
        if (sum == 10) break;
        if (dim1 >= (@as(i64, 1) << (pows[1] + 1))) {
            pows[1] += 1;
            sum += 1;
        }
        if (sum == 10) break;
        if (dim2 >= (@as(i64, 1) << (pows[2] + 1))) {
            pows[2] += 1;
            sum += 1;
        }
        if (sum == presum or sum == 10) break;
    }
    return .{
        @as(u32, 1) << pows[0],
        @as(u32, 1) << pows[1],
        @as(u32, 1) << pows[2],
    };
}

fn makeParams2(call: Conv1dCall) MLXConvParams2 {
    return .{
        .N = call.n,
        .C = call.c_in,
        .O = call.c_out,
        .iS = .{ call.l_in, 1 },
        .wS = .{ call.k_w, 1 },
        .oS = .{ call.l_out, 1 },
        .str = .{ call.stride, 1 },
        .pad = .{ call.padding, 0 },
        .kdil = .{ call.dilation, 1 },
        .idil = .{ 1, 1 },
        .in_strides = .{ call.in_strides[0], call.in_strides[1], 0, call.in_strides[2] },
        .wt_strides = .{ call.wt_strides[0], call.wt_strides[1], 0, call.wt_strides[2] },
        .out_strides = .{ call.out_strides[0], call.out_strides[1], 0, call.out_strides[2] },
        .groups = call.groups,
        .flip = false,
    };
}

fn makeParams1(call: Conv1dCall) MLXConvParams1 {
    return .{
        .N = call.n,
        .C = call.c_in,
        .O = call.c_out,
        .iS = .{call.l_in},
        .wS = .{call.k_w},
        .oS = .{call.l_out},
        .str = .{call.stride},
        .pad = .{call.padding},
        .kdil = .{call.dilation},
        .idil = .{1},
        .in_strides = call.in_strides,
        .wt_strides = call.wt_strides,
        .out_strides = call.out_strides,
        .groups = call.groups,
        .flip = false,
    };
}

/// Exact port of `implicit_gemm_conv_2D_gpu` (`conv.cpp:312-436`).
fn buildImplicit2dPlan(dtype: FloatDType, params: MLXConvParams2) ?Implicit2dPlan {
    const groups = params.groups;
    const c_per_group = @divExact(params.C, groups);
    const o_per_group = @divExact(params.O, groups);

    const implicit_m = std.math.cast(i32, @as(i64, params.N) * @as(i64, params.oS[0]) * @as(i64, params.oS[1])) orelse return null;
    const implicit_n = o_per_group;
    const implicit_k = std.math.cast(i32, @as(i64, params.wS[0]) * @as(i64, params.wS[1]) * @as(i64, c_per_group)) orelse return null;

    var wm: i32 = 2;
    var wn: i32 = 2;
    var bm: i32 = if (implicit_m >= 8192 and c_per_group >= 64) 64 else 32;
    var bn: i32 = if (bm == 64 or implicit_n >= 64) 64 else 32;
    const bk: i32 = 16;

    if (implicit_n <= 16) {
        bn = 8;
        wm = 4;
        wn = 1;
    }
    if (c_per_group == 8) {
        bm = 64;
    }

    const tn = ceilDivI32(implicit_n, bn);
    const tm = ceilDivI32(implicit_m, bm);
    const swizzle_log: i32 = 0;

    var n_channel_spec: i32 = 0;
    const channel_k_iters = ceilDivI32(c_per_group, bk);
    var gemm_k_iters = params.wS[0] * params.wS[1] * channel_k_iters;
    if (c_per_group <= 2) {
        gemm_k_iters = ceilDivI32(implicit_k, bk);
        n_channel_spec = c_per_group;
    } else if (c_per_group <= 4) {
        gemm_k_iters = ceilDivI32(params.wS[0] * params.wS[1] * 4, bk);
        n_channel_spec = c_per_group;
    } else if (c_per_group == 8) {
        gemm_k_iters = ceilDivI32(params.wS[0] * params.wS[1] * 8, bk);
        n_channel_spec = 8;
    }

    const small_filter = (n_channel_spec == 0) and (params.wS[0] <= 16 and params.wS[1] <= 16);

    const ijw = std.math.cast(i32, params.in_strides[2] * @as(i64, params.kdil[1])) orelse return null;
    const ijh = std.math.cast(i32, params.in_strides[1] * @as(i64, params.kdil[0])) orelse return null;
    const inp_jump_w = ijw;
    const inp_jump_h = ijh - (params.wS[1] - 1) * ijw;
    const inp_jump_c = bk - (params.wS[0] - 1) * ijh - (params.wS[1] - 1) * ijw;

    const fl_ch: u8 = if (small_filter) 's' else 'l';
    const kname = if (n_channel_spec == 0)
        KernelName.print(
            "implicit_gemm_conv_2d_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_channel_l_filter_{c}",
            .{ typeName(dtype), bm, bn, bk, wm, wn, fl_ch },
        )
    else
        KernelName.print(
            "implicit_gemm_conv_2d_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}_channel_{d}_filter_{c}",
            .{ typeName(dtype), bm, bn, bk, wm, wn, n_channel_spec, fl_ch },
        );

    return .{
        .kernel_name = kname,
        .conv_params = params,
        .gemm_params = .{
            .M = implicit_m,
            .N = implicit_n,
            .K = implicit_k,
            .gemm_k_iterations = gemm_k_iters,
            .inp_jump_w = inp_jump_w,
            .inp_jump_h = inp_jump_h,
            .inp_jump_c = inp_jump_c,
            .tiles_n = tn,
            .tiles_m = tm,
            .swizzle_log = swizzle_log,
        },
        .grid = .{ @intCast(tn), @intCast(tm), @intCast(groups) },
        .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
    };
}

/// Exact port of `implicit_gemm_conv_2D_general_gpu` (`conv.cpp:477-633`) for 1D (`idil = {1, 1}`, `flip = false`).
fn buildImplicit2dGeneralPlan(dtype: FloatDType, params: MLXConvParams2) ?Implicit2dGeneralPlan {
    const implicit_m = std.math.cast(i32, @as(i64, params.N) * @as(i64, params.oS[0]) * @as(i64, params.oS[1])) orelse return null;
    const implicit_n = params.O;
    const implicit_k = std.math.cast(i32, @as(i64, params.wS[0]) * @as(i64, params.wS[1]) * @as(i64, params.C)) orelse return null;

    // For idil = {1, 1}: lcm(1, x) / x == 1 for all jump factors.
    const adj_out_h = params.oS[0];
    const adj_out_w = params.oS[1];
    const adj_out_hw = adj_out_h * adj_out_w;
    const adj_implicit_m = params.N * adj_out_hw;

    const wm: i32 = 2;
    const wn: i32 = 2;
    const bm: i32 = if (adj_implicit_m >= 8192 and params.C >= 64) 64 else 32;
    const bn: i32 = if (bm == 64 and implicit_n >= 64) 64 else 32;
    const bk: i32 = 16;

    const tn = ceilDivI32(implicit_n, bn);
    const tm = ceilDivI32(adj_implicit_m, bm);
    const swizzle_log: i32 = 0;

    const gemm_k_iters = ceilDivI32(params.C, bk);
    const align_c = (@rem(params.C, bk) == 0);

    const ijw = std.math.cast(i32, params.in_strides[2] * @as(i64, params.kdil[1])) orelse return null;
    const ijh = std.math.cast(i32, params.in_strides[1] * @as(i64, params.kdil[0])) orelse return null;
    const inp_jump_w = ijw;
    const inp_jump_h = ijh - (params.wS[1] - 1) * ijw;
    const inp_jump_c = bk - (params.wS[0] - 1) * ijh - (params.wS[1] - 1) * ijw;

    return .{
        .kernel_name = KernelName.print(
            "implicit_gemm_conv_2d_general_{s}_bm{d}_bn{d}_bk{d}_wm{d}_wn{d}",
            .{ typeName(dtype), bm, bn, bk, wm, wn },
        ),
        .conv_params = params,
        .gemm_params = .{
            .M = implicit_m,
            .N = implicit_n,
            .K = implicit_k,
            .gemm_k_iterations = gemm_k_iters,
            .inp_jump_w = inp_jump_w,
            .inp_jump_h = inp_jump_h,
            .inp_jump_c = inp_jump_c,
            .tiles_n = tn,
            .tiles_m = tm,
            .swizzle_log = swizzle_log,
        },
        .jump_params = .{
            .f_wgt_jump_h = 1,
            .f_wgt_jump_w = 1,
            .f_out_jump_h = 1,
            .f_out_jump_w = 1,
            .adj_out_h = adj_out_h,
            .adj_out_w = adj_out_w,
            .adj_out_hw = adj_out_hw,
            .adj_implicit_m = adj_implicit_m,
        },
        .base_h = .{ .weight_base = 0, .weight_size = params.wS[0] },
        .base_w = .{ .weight_base = 0, .weight_size = params.wS[1] },
        .align_c = align_c,
        .grid = .{ @intCast(tn), @intCast(tm), 1 },
        .group_dims = .{ 32, @intCast(wn), @intCast(wm) },
    };
}

/// Exact port of `conv_1D_gpu` (`conv.cpp:1519-1597`) + `dispatch_conv_2D_gpu` (`conv.cpp:1395-1467`)
/// for `mlx_conv1d` (`in_dilation = 1`, `flip = false`).
pub fn routeConv1d(call: Conv1dCall) Conv1dRoute {
    if (call.n <= 0 or call.l_in <= 0 or call.c_in <= 0 or call.c_out <= 0 or call.k_w <= 0 or call.l_out <= 0 or call.stride <= 0 or call.dilation <= 0 or call.groups <= 0) {
        return .invalid;
    }
    if (@rem(call.c_in, call.groups) != 0 or @rem(call.c_out, call.groups) != 0) return .invalid;

    const tname = typeName(call.dtype);

    // Branch 1: `depthwise_conv_1D_gpu` (`conv.cpp:1540-1546`)
    if (call.groups == call.c_in and call.groups == call.c_out and
        call.stride == 1 and call.dilation == 1 and
        (call.padding == 0 or call.k_w <= call.l_out))
    {
        const max_i32: i64 = std.math.maxInt(i32);
        const large = call.in_elem_count > max_i32 or call.out_elem_count > max_i32;
        const kname = if (large)
            KernelName.print("depthwise_conv_1d_{s}_large", .{tname})
        else
            KernelName.print("depthwise_conv_1d_{s}", .{tname});
        return .{ .depthwise_1d = .{
            .large = large,
            .kernel_name = kname,
            .strides_i32 = if (large) .{ 0, 0, 0 } else .{
                @intCast(call.in_strides[0]),
                @intCast(call.in_strides[1]),
                @intCast(call.in_strides[2]),
            },
            .strides_i64 = call.in_strides,
            .k_w = call.k_w,
            .l_in = call.l_in,
            .padding = call.padding,
            .grid = .{ @intCast(call.c_in), @intCast(call.l_out), @intCast(call.n) },
            .group_dims = getBlockDims(call.c_in, call.l_out, call.n),
        } };
    }

    const c_per_group = @divExact(call.c_in, call.groups);
    const o_per_group = @divExact(call.c_out, call.groups);

    // Branch 2: `dispatch_conv_2D_gpu` (`conv.cpp:1551-1575` -> `conv.cpp:1395-1467`)
    if ((c_per_group <= 4 or c_per_group == 8 or @rem(c_per_group, 16) == 0) and
        (o_per_group <= 16 or @rem(o_per_group, 16) == 0))
    {
        const params2 = makeParams2(call);

        if (call.groups > 1) {
            // Branch 2a: `depthwise_conv_2D_gpu` (`conv.cpp:1410-1416`)
            if (c_per_group == 1 and o_per_group == 1 and call.dilation == 1 and
                call.k_w <= 7 and call.stride <= 2 and
                params2.wt_strides[1] == 1 and
                @rem(call.c_in, 8) == 0 and call.c_in == call.c_out)
            {
                const tc: i32 = 8;
                const tw: i32 = 8;
                const th: i32 = 4;
                return .{ .depthwise_2d = .{
                    .kernel_name = KernelName.print("depthwise_conv_2d_{s}", .{tname}),
                    .conv_params = params2,
                    .grid = .{
                        @intCast(@divExact(call.c_in, tc)),
                        1, // (oS[1] + tw - 1) / tw == (1 + 7) / 8 == 1
                        @intCast(ceilDivI32(call.l_out, th) * call.n),
                    },
                    .group_dims = .{ @intCast(tc), @intCast(tw), @intCast(th) },
                } };
            }

            // Branch 2b: grouped `implicit_gemm_conv_2D_gpu` (`conv.cpp:1418-1420`)
            const plan = buildImplicit2dPlan(call.dtype, params2) orelse return .invalid;
            return .{ .implicit_2d = plan };
        }

        // groups == 1 inside `dispatch_conv_2D_gpu` (`conv.cpp:1438-1467`)
        // Note: wS[1] == 1 so Winograd (wS[0] == 3 && wS[1] == 3) is never taken for 1D.
        const out_large = (@as(i64, call.n) * @as(i64, call.l_out)) >= 256;
        const specialized_channels = (call.c_in <= 4 or @rem(call.c_in, 16) == 0) and
            (call.c_out <= 16 or @rem(call.c_out, 16) == 0);
        const out_channels_aligned = (call.c_out <= 16 or @rem(call.c_out, 16) == 0);

        // Branch 2c: `pad_in_channels_conv_2D_gpu` (`conv.cpp:1446-1452`)
        if (call.stride == 1 and out_large and !specialized_channels and out_channels_aligned and call.k_w >= 9) {
            const extra_c = ceilDivI32(call.c_in, 16) * 16 - call.c_in;
            const padded_params = params2.withPaddedInChannels(extra_c);
            const inner = buildImplicit2dPlan(call.dtype, padded_params) orelse return .invalid;
            return .{ .pad_in_channels_2d = .{ .extra_c = extra_c, .inner = inner } };
        }

        // Branch 2b: ungrouped `implicit_gemm_conv_2D_gpu` (`conv.cpp:1456-1458`)
        if (specialized_channels) {
            const plan = buildImplicit2dPlan(call.dtype, params2) orelse return .invalid;
            return .{ .implicit_2d = plan };
        }

        // Branch 2d: `implicit_gemm_conv_2D_general_gpu` (`conv.cpp:1460-1461`)
        if ((@rem(call.c_in, 16) == 0 and @rem(call.c_out, 16) == 0) or out_large) {
            const plan = buildImplicit2dGeneralPlan(call.dtype, params2) orelse return .invalid;
            return .{ .implicit_2d_general = plan };
        }

        // Branch 2e: `explicit_gemm_conv_ND_gpu<2>` (`conv.cpp:1465-1466`)
        const implicit_m = std.math.cast(i32, @as(i64, call.n) * @as(i64, call.l_out)) orelse return .invalid;
        const implicit_k = std.math.cast(i32, @as(i64, call.k_w) * @as(i64, call.c_in)) orelse return .invalid;
        return .{ .explicit_nd2 = .{
            .unfold_kernel = KernelName.print("naive_unfold_nd_{s}_2", .{tname}),
            .conv_params = params2,
            .implicit_m = implicit_m,
            .implicit_n = call.c_out,
            .implicit_k = implicit_k,
        } };
    }

    // Branch 3: `explicit_gemm_conv_group_ND_gpu<1>` / `explicit_gemm_conv_ND_gpu<1>` (`conv.cpp:1592-1596`)
    const params1 = makeParams1(call);
    const implicit_m = std.math.cast(i32, @as(i64, call.n) * @as(i64, call.l_out)) orelse return .invalid;
    if (call.groups > 1) {
        const implicit_k = std.math.cast(i32, @as(i64, call.k_w) * @as(i64, c_per_group)) orelse return .invalid;
        return .{ .explicit_group_nd1 = .{
            .unfold_kernel = KernelName.print("naive_unfold_transpose_nd_{s}_1", .{tname}),
            .conv_params = params1,
            .implicit_m = implicit_m,
            .implicit_n = o_per_group,
            .implicit_k = implicit_k,
            .groups = call.groups,
            .c_per_group = c_per_group,
            .o_per_group = o_per_group,
        } };
    }

    const implicit_k = std.math.cast(i32, @as(i64, call.k_w) * @as(i64, call.c_in)) orelse return .invalid;
    return .{ .explicit_nd1 = .{
        .unfold_kernel = KernelName.print("naive_unfold_nd_{s}_1", .{tname}),
        .conv_params = params1,
        .implicit_m = implicit_m,
        .implicit_n = call.c_out,
        .implicit_k = implicit_k,
    } };
}

pub fn unfoldGridAndGroup(c_in: i32, kernel_elems: i32, tile_rows: i32) struct { grid: [3]u32, group: [3]u32 } {
    const c_u32: u32 = @intCast(c_in);
    const tgp_x_raw: u32 = @min(c_u32, 64);
    const tgp_x: u32 = 32 * ((tgp_x_raw + 31) / 32);
    const tgp_y: u32 = 256 / tgp_x;
    const grid = [3]u32{ c_u32, @intCast(kernel_elems), @intCast(tile_rows) };
    const group = [3]u32{ @min(tgp_x, grid[0]), @min(tgp_y, grid[1]), 1 };
    return .{ .grid = grid, .group = group };
}
