// SPDX-License-Identifier: Apache-2.0
//! Single route & encoder owner for Stock MLX v0.33.0 `gated_delta_update` Metal kernels
//! (`packages/quickgroup-ops/kernels/qs_mlx_gated_delta_update{,_nax}.metal`, #1369).
//!
//! Structure follows the two-stage Stock MLX routing contract:
//! 1. Stock MLX v0.33.0 decision functions ported 1-to-1 with original names, inputs, order, and
//!    exact file:line references:
//!    - `gated_delta_chunk_size` (`mlx/backend/metal/gated_delta_update.cpp:18-30`)
//!    - `gated_delta_ckpt` (`mlx/backend/metal/gated_delta_update.cpp:42-48`)
//!    - `supported_gated_delta_shape` (`mlx/backend/metal/gated_delta_update.cpp:54-61`)
//!    - `GatedDeltaUpdate::use_fallback` (`mlx/backend/metal/gated_delta_update.cpp:82-92`)
//!    - `GatedDeltaUpdate::eval_gpu` kernel selection & grid math
//!      (`mlx/backend/metal/gated_delta_update.cpp:124-248`)
//! 2. Ticketed `op_contract` encoder (`encodeGatedDelta`) dispatching the exact verbatim Stock
//!    kernel in `.kg_ops_mlx_gated_delta_update` / `.kg_ops_mlx_gated_delta_update_nax`.

const std = @import("std");
const metal_units = @import("metal_units");
const op_contract = @import("op_contract");
const ext = @import("quicksilver").ext;
const root = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const stock_route = @import("stock_route.zig");

pub const FloatDType = stock_route.FloatDType;
pub const KernelName = stock_route.KernelName;

pub const GatedDeltaKind = enum {
    /// `gated_delta_fused_nax_{type}_{Dk}_{Dv}_{Hk}_{Hv}_16_{ckpt}` (`gated_delta_update.cpp:162-186`)
    nax_chunk,
    /// `gated_delta_fused_chunk_{type}_{Dk}_{Dv}_{Hk}_{Hv}_8` (`gated_delta_update.cpp:188-208`)
    simd_chunk,
    /// `seq_gated_delta_{type}_{Dk}_{Dv}_{Hk}_{Hv}_{ckpt}` (`gated_delta_update.cpp:210-243`)
    seq,
};

pub const GatedDeltaCall = struct {
    dtype: FloatDType,
    B: i32,
    T: i32,
    Hk: i32,
    Dk: i32,
    Hv: i32,
    Dv: i32,
    vectorized_g: bool,
    has_mask: bool,
    store_steps: bool = false,
    /// 0: final state only; c in (0, T): states after step c and step T (S=2); T: every step (S=T).
    state_step: i32 = 0,
    supports_nax: bool,
    /// Stock MLX `env::enable_tf32()` (defaults to `true`, `mlx/utils.h:193`).
    enable_tf32: bool = true,
    /// `MLX_GATED_DELTA_CHUNK` (`gated_delta_update.cpp:25`, default `-1`).
    env_chunk: i32 = -1,
    /// `MLX_GATED_DELTA_CKPT` (`gated_delta_update.cpp:43`, default `16`).
    env_ckpt: i32 = 16,
    /// `MLX_GATED_DELTA_FALLBACK` (`mlx/fast.cpp:1231`, default `false`).
    env_fallback: bool = false,
    is_gpu: bool = true,
};

pub const KernelPlan = struct {
    kind: GatedDeltaKind,
    unit: metal_units.UnitId,
    dtype: FloatDType,
    chunk: i32,
    ckpt: i32,
    T: i32,
    vectorized_g: bool,
    has_mask: bool,
    store_steps: bool,
    state_step: i32 = 0,
    grid: [3]u32,
    threads: [3]u32,
    kernel_name: KernelName,
    pub fn fnNameZ(self: *const KernelPlan) [:0]const u8 {
        return self.kernel_name.sliceZ();
    }
};

pub const GatedDeltaPlan = union(enum) {
    fallback,
    kernel: KernelPlan,
};

/// Stock MLX v0.33.0 `supported_gated_delta_shape` (`mlx/backend/metal/gated_delta_update.cpp:54-61`).
pub fn supported_gated_delta_shape(Hk: i32, Dk: i32, Hv: i32, Dv: i32) bool {
    if (Dk != 128 or Dv != 128) return false;
    return (Hk == 24 and Hv == 24) or
        (Hk == 32 and Hv == 32) or
        (Hk == 16 and Hv == 32) or
        (Hk == 16 and Hv == 48) or
        (Hk == 16 and Hv == 16) or
        (Hk == 16 and Hv == 64);
}

/// Stock MLX v0.33.0 `GatedDeltaUpdate::use_fallback` (`mlx/backend/metal/gated_delta_update.cpp:82-92`).
pub fn use_fallback(Hk: i32, Dk: i32, Hv: i32, Dv: i32, has_mask: bool, is_gpu: bool) bool {
    _ = has_mask;
    if (!is_gpu) return true;
    return !supported_gated_delta_shape(Hk, Dk, Hv, Dv);
}

/// Stock MLX v0.33.0 `gated_delta_chunk_size` (`mlx/backend/metal/gated_delta_update.cpp:18-30`).
pub fn gated_delta_chunk_size(
    dtype: FloatDType,
    vectorized_g: bool,
    T: i32,
    supports_nax: bool,
    enable_tf32: bool,
    env_chunk: i32,
) i32 {
    if (vectorized_g) return 1;
    const nax = supports_nax and (enable_tf32 or dtype != .float32);
    var c = env_chunk;
    if (c < 0) {
        c = if (T > 8) (if (nax) @as(i32, 16) else @as(i32, 8)) else 1;
    }
    return if (c == 16 and !nax) 8 else c;
}

/// Stock MLX v0.33.0 `gated_delta_ckpt` (`mlx/backend/metal/gated_delta_update.cpp:42-48`).
pub fn gated_delta_ckpt(chunk: i32, env_ckpt: i32) i32 {
    var c = env_ckpt;
    if (c != 1 and c != 4 and c != 8 and c != 16) c = 16;
    return if (chunk == 16) c else 1;
}

fn formatKernelName(comptime fmt: []const u8, args: anytype) KernelName {
    var k: KernelName = .{};
    const s = std.fmt.bufPrint(k.buf[0 .. k.buf.len - 1], fmt, args) catch unreachable;
    k.len = s.len;
    k.buf[k.len] = 0;
    return k;
}

/// Stock MLX v0.33.0 `GatedDeltaUpdate::eval_gpu` route decision
/// (`mlx/fast.cpp:1230-1233`, `mlx/backend/metal/gated_delta_update.cpp:124-248`).
pub fn planGatedDelta(call: GatedDeltaCall) ext.Error!GatedDeltaPlan {
    if (call.env_fallback or use_fallback(call.Hk, call.Dk, call.Hv, call.Dv, call.has_mask, call.is_gpu)) {
        return .fallback;
    }

    const store_steps = call.store_steps or call.state_step > 0;
    const chunk = if (store_steps or call.has_mask)
        1
    else
        gated_delta_chunk_size(
            call.dtype,
            call.vectorized_g,
            call.T,
            call.supports_nax,
            call.enable_tf32,
            call.env_chunk,
        );
    const ckpt = gated_delta_ckpt(chunk, call.env_ckpt);
    const tstr = call.dtype.typeString();
    const bhv: u32 = @intCast(call.B * call.Hv);

    return switch (chunk) {
        16 => .{
            .kernel = .{
                .kind = .nax_chunk,
                .unit = .kg_ops_mlx_gated_delta_update_nax,
                .dtype = call.dtype,
                .chunk = chunk,
                .ckpt = ckpt,
                .T = call.T,
                .vectorized_g = call.vectorized_g,
                .has_mask = call.has_mask,
                .store_steps = store_steps,
                .state_step = call.state_step,
                .grid = .{ 32, @intCast(@divExact(call.Dv, 16)), bhv },
                .threads = .{ 32, 4, 1 },
                .kernel_name = formatKernelName(
                    "gated_delta_fused_nax_{s}_{d}_{d}_{d}_{d}_{d}_{d}",
                    .{ tstr, call.Dk, call.Dv, call.Hk, call.Hv, chunk, ckpt },
                ),
            },
        },
        8 => .{
            .kernel = .{
                .kind = .simd_chunk,
                .unit = .kg_ops_mlx_gated_delta_update,
                .dtype = call.dtype,
                .chunk = chunk,
                .ckpt = ckpt,
                .T = call.T,
                .vectorized_g = call.vectorized_g,
                .has_mask = call.has_mask,
                .store_steps = store_steps,
                .state_step = call.state_step,
                .grid = .{ 32, @intCast(@divExact(call.Dv, 8)), bhv },
                .threads = .{ 32, 4, 1 },
                .kernel_name = formatKernelName(
                    "gated_delta_fused_chunk_{s}_{d}_{d}_{d}_{d}_{d}",
                    .{ tstr, call.Dk, call.Dv, call.Hk, call.Hv, chunk },
                ),
            },
        },
        0, 1 => .{
            .kernel = .{
                .kind = .seq,
                .unit = .kg_ops_mlx_gated_delta_update,
                .dtype = call.dtype,
                .chunk = chunk,
                .ckpt = ckpt,
                .T = call.T,
                .vectorized_g = call.vectorized_g,
                .has_mask = call.has_mask,
                .store_steps = store_steps,
                .state_step = call.state_step,
                .grid = .{ 32, @intCast(call.Dv), bhv },
                .threads = .{ 32, 4, 1 },
                .kernel_name = formatKernelName(
                    "seq_gated_delta_{s}_{d}_{d}_{d}_{d}_{d}",
                    .{ tstr, call.Dk, call.Dv, call.Hk, call.Hv, ckpt },
                ),
            },
        },
        else => ext.Error.UnsupportedOperation,
    };
}

const StockGatedDeltaArg = enum {
    q,
    k,
    v,
    h0,
    g,
    beta,
    out,
    hf,
    mask,
    dummy,
};

const StockGatedDeltaRoute = enum { stock };

const StockGatedDeltaExtra = struct {
    T: u32,
    state_step: i32 = 0,
};

const StockGatedDeltaDims = struct {
    elems: u64,
};

fn stockGatedDeltaDims(
    facts: *const op_contract.Facts(StockGatedDeltaArg),
    extra: StockGatedDeltaExtra,
) op_contract.Error!op_contract.Need(StockGatedDeltaArg, StockGatedDeltaDims) {
    const qf = facts.get(.q) orelse return error.InvalidShape;
    const kf = facts.get(.k) orelse return error.InvalidShape;
    const vf = facts.get(.v) orelse return error.InvalidShape;
    const h0f = facts.get(.h0) orelse return error.InvalidShape;
    const gf = facts.get(.g) orelse return error.InvalidShape;
    const bf = facts.get(.beta) orelse return error.InvalidShape;
    const outf = facts.get(.out) orelse return error.InvalidShape;
    const hff = facts.get(.hf) orelse return error.InvalidShape;

    if (qf.ndim != 4 or kf.ndim != 4 or vf.ndim != 4 or h0f.ndim != 4 or outf.ndim != 4) {
        return error.InvalidShape;
    }
    const B = qf.shape[0];
    const T = qf.shape[1];
    const Hk = qf.shape[2];
    const Dk = qf.shape[3];
    const Hv = vf.shape[2];
    const Dv = vf.shape[3];
    if (B <= 0 or T <= 0 or @as(u32, @intCast(T)) != extra.T) return error.InvalidShape;
    if (!supported_gated_delta_shape(Hk, Dk, Hv, Dv)) {
        return error.InvalidShape;
    }
    if (kf.shape[0] != B or kf.shape[1] != T or kf.shape[2] != Hk or kf.shape[3] != Dk) return error.InvalidShape;
    if (vf.shape[0] != B or vf.shape[1] != T) return error.InvalidShape;
    if (outf.shape[0] != B or outf.shape[1] != T or outf.shape[2] != Hv or outf.shape[3] != Dv) return error.InvalidShape;
    if (h0f.shape[0] != B or h0f.shape[1] != Hv or h0f.shape[2] != Dv or h0f.shape[3] != Dk) return error.InvalidShape;
    const hf_slices: u64 = if (extra.state_step > 0) blk_hf: {
        if (extra.state_step > T) return error.InvalidShape;
        const S: i32 = if (extra.state_step == T) T else 2;
        if (hff.ndim != 5 or hff.shape[0] != S or hff.shape[1] != B or hff.shape[2] != Hv or hff.shape[3] != Dv or hff.shape[4] != Dk) {
            return error.InvalidShape;
        }
        break :blk_hf @intCast(S);
    } else blk_hf: {
        if (extra.state_step != 0) return error.InvalidShape;
        if (hff.ndim != 4 or hff.shape[0] != B or hff.shape[1] != Hv or hff.shape[2] != Dv or hff.shape[3] != Dk) {
            return error.InvalidShape;
        }
        break :blk_hf 1;
    };
    if (bf.ndim != 3 or bf.shape[0] != B or bf.shape[1] != T or bf.shape[2] != Hv) return error.InvalidShape;
    const g_scalar_ok = gf.ndim == 3 and gf.shape[0] == B and gf.shape[1] == T and gf.shape[2] == Hv;
    const g_vec_ok = gf.ndim == 4 and gf.shape[0] == B and gf.shape[1] == T and gf.shape[2] == Hv and gf.shape[3] == Dk;
    if (!g_scalar_ok and !g_vec_ok) return error.InvalidShape;

    const bu: u64 = @intCast(B);
    const tu: u64 = @intCast(T);
    const hku: u64 = @intCast(Hk);
    const dku: u64 = @intCast(Dk);
    const hvu: u64 = @intCast(Hv);
    const dvu: u64 = @intCast(Dv);
    const q_elems = bu * tu * hku * dku;
    const v_elems = bu * tu * hvu * dvu;
    const state_elems = bu * hvu * dvu * dku;
    const beta_elems = bu * tu * hvu;
    const g_elems: u64 = if (gf.ndim == 4) beta_elems * dku else beta_elems;

    var elems: std.EnumArray(StockGatedDeltaArg, u64) = .initFill(0);
    elems.set(.q, q_elems);
    elems.set(.k, q_elems);
    elems.set(.v, v_elems);
    elems.set(.h0, state_elems);
    elems.set(.g, g_elems);
    elems.set(.beta, beta_elems);
    elems.set(.out, v_elems);
    elems.set(.hf, hf_slices * state_elems);
    if (facts.get(.mask)) |mf| {
        if (mf.ndim != 2 or mf.shape[0] != B or mf.shape[1] != T) return error.InvalidShape;
        elems.set(.mask, bu * tu);
    }
    if (facts.get(.dummy)) |df| {
        if (df.ndim != 1 or df.shape[0] != 1) return error.InvalidShape;
        elems.set(.dummy, 1);
    }
    return .{
        .dims = .{ .elems = v_elems },
        .elems = elems,
    };
}

const HeadPair = struct { hk: []const u8, hv: []const u8 };
const supported_head_pairs = [_]HeadPair{
    .{ .hk = "24", .hv = "24" },
    .{ .hk = "32", .hv = "32" },
    .{ .hk = "16", .hv = "32" },
    .{ .hk = "16", .hv = "48" },
    .{ .hk = "16", .hv = "16" },
    .{ .hk = "16", .hv = "64" },
};
const ckpt_strs = [_][]const u8{ "1", "4", "8", "16" };

fn comptimeKernelList(comptime kind: GatedDeltaKind, comptime fdt: FloatDType) []const [:0]const u8 {
    return comptime blk: {
        const t = fdt.typeString();
        const count = switch (kind) {
            .simd_chunk => supported_head_pairs.len,
            .nax_chunk, .seq => supported_head_pairs.len * ckpt_strs.len,
        };
        var names: [count][:0]const u8 = undefined;
        var idx: usize = 0;
        for (supported_head_pairs) |hp| {
            switch (kind) {
                .simd_chunk => {
                    names[idx] = "gated_delta_fused_chunk_" ++ t ++ "_128_128_" ++ hp.hk ++ "_" ++ hp.hv ++ "_8";
                    idx += 1;
                },
                .nax_chunk => {
                    for (ckpt_strs) |ck| {
                        names[idx] = "gated_delta_fused_nax_" ++ t ++ "_128_128_" ++ hp.hk ++ "_" ++ hp.hv ++ "_16_" ++ ck;
                        idx += 1;
                    }
                },
                .seq => {
                    for (ckpt_strs) |ck| {
                        names[idx] = "seq_gated_delta_" ++ t ++ "_128_128_" ++ hp.hk ++ "_" ++ hp.hv ++ "_" ++ ck;
                        idx += 1;
                    }
                },
            }
        }
        const final = names;
        break :blk &final;
    };
}

fn stockGatedDeltaContract(
    comptime kind: GatedDeltaKind,
    comptime fdt: FloatDType,
) op_contract.OpContract(StockGatedDeltaArg, StockGatedDeltaRoute, StockGatedDeltaExtra, StockGatedDeltaDims) {
    const dt = fdt.toDType();
    return .{
        .args = .init(.{
            .q = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .k = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .v = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .h0 = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(.float32),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .g = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.range(3, 4),
                .dtypes = op_contract.DTypeSet.only(.float32),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .beta = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.exact(3),
                .dtypes = op_contract.DTypeSet.only(.float32),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(dt),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .hf = .{
                .role = .buffer_wo,
                .required = true,
                .rank = if (kind == .seq) op_contract.Rank.range(4, 5) else op_contract.Rank.exact(4),
                .dtypes = op_contract.DTypeSet.only(.float32),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .mask = .{
                .role = .buffer_ro,
                .required = false,
                .rank = op_contract.Rank.exact(2),
                .dtypes = op_contract.DTypeSet.only(.bool_),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
            .dummy = .{
                .role = .buffer_wo,
                .required = kind == .nax_chunk,
                .rank = op_contract.Rank.exact(1),
                .dtypes = op_contract.DTypeSet.only(.float32),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = comptimeKernelList(kind, fdt) }),
        .dims = stockGatedDeltaDims,
    };
}

fn encodeGatedDeltaWithContract(
    comptime kind: GatedDeltaKind,
    comptime fdt: FloatDType,
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: KernelPlan,
    qt: ext.Tensor,
    kt: ext.Tensor,
    vt: ext.Tensor,
    h0t: ext.Tensor,
    gt: ext.Tensor,
    bt: ext.Tensor,
    out_t: ext.Tensor,
    hf_t: ext.Tensor,
    mask_t: ?ext.Tensor,
    dummy_t: ?ext.Tensor,
) ext.Error!void {
    const contract = comptime stockGatedDeltaContract(kind, fdt);
    var facts: op_contract.Facts(StockGatedDeltaArg) = .init(.{
        .q = qt.facts(),
        .k = kt.facts(),
        .v = vt.facts(),
        .h0 = h0t.facts(),
        .g = gt.facts(),
        .beta = bt.facts(),
        .out = out_t.facts(),
        .hf = hf_t.facts(),
        .mask = if (mask_t) |m| m.facts() else null,
        .dummy = if (dummy_t) |d| d.facts() else null,
    });
    const v = try op_contract.validate(&contract, .stock, &facts, .{ .T = @intCast(plan.T), .state_step = plan.state_step });
    const ticket = v.ticket();

    var fc: ext.device.FnConstants = .none;
    switch (kind) {
        .nax_chunk => try fc.putBool(200, false), // save_state_cache = false (gated_delta_update_nax.h:15)
        .simd_chunk => {}, // gated_delta_fused_chunk declares no function constants (gated_delta_update.h:168)
        .seq => {
            try fc.putBool(200, false); // save_state = false
            try fc.putBool(201, plan.vectorized_g);
            try fc.putBool(202, plan.store_steps);
            try fc.putBool(203, plan.has_mask);
        },
    }

    const pso = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines,
        ctx.dev,
        .msl,
        metal_units.get(plan.unit).source,
        plan.fnNameZ(),
        .mlx_stock,
        &fc,
    );
    try enc.bindSpecializedPipeline(ticket, pso, &fc);
    try enc.setTensorReadOnly(qt, 0);
    try enc.setTensorReadOnly(kt, 1);
    try enc.setTensorReadOnly(vt, 2);
    try enc.setTensorReadOnly(h0t, 3);
    try enc.setTensorReadOnly(gt, 4);
    try enc.setTensorReadOnly(bt, 5);
    try enc.setTensor(out_t, 6);
    try enc.setTensor(hf_t, 7);
    var t_i32: i32 = plan.T;
    try enc.setValue(i32, &t_i32, 8);
    if (kind == .nax_chunk) {
        const dt = dummy_t orelse return ext.Error.InvalidShape;
        try enc.setTensor(dt, 9);
        try enc.setTensor(dt, 10);
        try enc.setTensor(dt, 11);
    } else if (kind == .seq) {
        if (plan.store_steps) {
            var step_i32: i32 = plan.state_step;
            var state_stride: u64 = @as(u64, @intCast(h0t.shape[0])) *
                @as(u64, @intCast(h0t.shape[1])) *
                @as(u64, @intCast(h0t.shape[2])) *
                @as(u64, @intCast(h0t.shape[3]));
            try enc.setValue(i32, &step_i32, 10);
            try enc.setValue(u64, &state_stride, 11);
        }
        if (plan.has_mask) {
            const mt = mask_t orelse return ext.Error.InvalidShape;
            try enc.setTensorReadOnly(mt, 12);
        }
    }
    try enc.launchThreads(ticket, plan.grid, plan.threads);
}

pub fn encodeGatedDelta(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: KernelPlan,
    qt: ext.Tensor,
    kt: ext.Tensor,
    vt: ext.Tensor,
    h0t: ext.Tensor,
    gt: ext.Tensor,
    bt: ext.Tensor,
    out_t: ext.Tensor,
    hf_t: ext.Tensor,
    mask_t: ?ext.Tensor,
    dummy_t: ?ext.Tensor,
) ext.Error!void {
    switch (plan.kind) {
        inline else => |comptime_kind| switch (plan.dtype) {
            inline else => |comptime_fdt| {
                return encodeGatedDeltaWithContract(
                    comptime_kind,
                    comptime_fdt,
                    ctx,
                    enc,
                    plan,
                    qt,
                    kt,
                    vt,
                    h0t,
                    gt,
                    bt,
                    out_t,
                    hf_t,
                    mask_t,
                    dummy_t,
                );
            },
        },
    }
}
