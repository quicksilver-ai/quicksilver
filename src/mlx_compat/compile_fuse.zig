// SPDX-License-Identifier: Apache-2.0
//! Single-owner prebuilt chain table, AST/DAG pattern matcher, and fusion counters for
//! `mlx_compile` elementwise chain fusion (#1351).
//!
//! Pure decision module: knows nothing about GPU buffers, encoders, or Metal pipelines.
//! Matches recorded elementwise tapes against the fixed prebuilt activation table
//! (`packages/groups/ops/kernels/qs_mlx_compiled_act.metal`).

const std = @import("std");
const ext = @import("../ext/root.zig");
const stock_binary = @import("stock_binary.zig");

pub const MAX_TAPE_NODES: usize = 32;
pub const MAX_TAPE_INPUTS: usize = 16;

pub const TapeOp = enum(u8) {
    // Unary
    sigmoid,
    tanh,
    erf,
    exp,
    abs,
    negative,
    square,
    stop_gradient,
    astype,
    // Binary
    add,
    subtract,
    multiply,
    divide,
    power,
    maximum,
    minimum,
    logaddexp,
};

pub const Operand = union(enum) {
    /// Index into `nodes[0..cur_idx]` recorded earlier in the same compile tape.
    node: u16,
    /// External tensor input index (deduplicated by `*ArrayBox` identity).
    input: u16,
    /// Compile-time-known 0-D scalar constant, already cast to the node's promoted float dtype
    /// (`u16` bits for `bfloat16`/`float16`, `u32` bits for `float32`).
    scalar_bits: u32,

    pub fn eql(a: Operand, b: Operand) bool {
        return switch (a) {
            .node => |ia| b == .node and b.node == ia,
            .input => |ia| b == .input and b.input == ia,
            .scalar_bits => |ba| b == .scalar_bits and b.scalar_bits == ba,
        };
    }
};

pub const TapeNode = struct {
    op: TapeOp,
    dtype: ext.DType,
    lhs: Operand,
    rhs: ?Operand = null,
};

/// Single authoritative list of prebuilt fused chains for `mlx_compile`.
pub const ChainKind = enum(u8) {
    // 1-input activations (qs_mlx_compiled_act.metal)
    silu,
    gelu,
    gelu_approx,
    gelu_approx_plain,
    gelu_fast_approx,
    // 2-input gated activations (qs_mlx_compiled_act.metal; in0 = gate, in1 = x)
    swiglu,
    geglu,
    geglu_plain,
    geglu_exact,
    geglu_fast,
    // Extra 1-input activations & Qwen4 hc_act (qs_mlx_compiled_extra.metal)
    relu,
    relu2,
    relu6,
    softplus,
    log_sigmoid,
    softsign,
    mish,
    hardswish,
    hard_tanh,
    celu1,
    hc_act,
    // Qwen3.5 GDN & GPT-OSS chains (qs_mlx_compiled_extra.metal)
    swiglu_f32,
    swiglu_oai,
    gdn_g,
    gdn_g_beta,

    pub fn isBinary(self: ChainKind) bool {
        return switch (self) {
            .swiglu, .swiglu_f32, .swiglu_oai, .geglu, .geglu_plain, .geglu_exact, .geglu_fast => true,
            else => false,
        };
    }

    pub fn stockUnaryOpName(self: ChainKind) ?[]const u8 {
        return switch (self) {
            .silu => "FusedSilu",
            .gelu => "FusedGelu",
            .gelu_approx => "FusedGeluApprox",
            .gelu_approx_plain => "FusedGeluApproxPlain",
            .gelu_fast_approx => "FusedGeluFastApprox",
            .relu => "FusedRelu",
            .relu2 => "FusedRelu2",
            .relu6 => "FusedRelu6",
            .softplus => "FusedSoftplus",
            .log_sigmoid => "FusedLogSigmoid",
            .softsign => "FusedSoftsign",
            .mish => "FusedMish",
            .hardswish => "FusedHardswish",
            .hard_tanh => "FusedHardTanh",
            .celu1 => "FusedCelu1",
            .hc_act => "FusedHcAct",
            else => null,
        };
    }

    pub fn stockBinaryOp(self: ChainKind) ?stock_binary.BinaryOp {
        return switch (self) {
            .swiglu => .fused_swiglu,
            .swiglu_f32 => .fused_swiglu_f32,
            .swiglu_oai => .fused_swiglu_oai,
            .geglu => .fused_geglu,
            .geglu_plain => .fused_geglu_plain,
            .geglu_exact => .fused_geglu_exact,
            .geglu_fast => .fused_geglu_fast,
            else => null,
        };
    }
};

pub const MatchResult = struct {
    kind: ChainKind,
    dtype: ext.DType,
    in0: u16,
    in1: ?u16 = null,
    /// For `.gdn_g`: `in0 = a_log`, `in1 = a_cand0`, `in2 = a_cand1` (one is `(..., H)`, other is `(H,)`),
    /// `aux_dtype = a_log.dtype` (`dtype` is `a.dtype`).
    in2: ?u16 = null,
    aux_dtype: ?ext.DType = null,
    /// For `.swiglu_oai`: captured target-dtype scalar bits (`alpha`, `limit`, `-limit`).
    scalar0_bits: u32 = 0,
    scalar1_bits: u32 = 0,
    scalar2_bits: u32 = 0,
};

pub const TwoOutputMatch = struct {
    kind: ChainKind, // .gdn_g_beta
    dtype: ext.DType,
    a_log_dtype: ext.DType,
    g_root: u16,
    beta_root: u16,
    in_a_log: u16,
    in_a_cand0: u16,
    in_a_cand1: u16,
    in_b: u16,
};

pub const CHAIN_KIND_COUNT: usize = @typeInfo(ChainKind).@"enum".field_names.len;

pub const StatsSnapshot = struct {
    fused_total: u64,
    unfused_total: u64,
    /// Groups that ran in a kernel made from MLX's text.
    generated_total: u64,
    fused_by_kind: [CHAIN_KIND_COUNT]u64,
};

const StatsAtomic = struct {
    fused_total: std.atomic.Value(u64) = .init(0),
    unfused_total: std.atomic.Value(u64) = .init(0),
    generated_total: std.atomic.Value(u64) = .init(0),
    fused_by_kind: [CHAIN_KIND_COUNT]std.atomic.Value(u64) = @splat(.init(0)),
};

var g_stats: StatsAtomic = .{};

pub fn recordFused(kind: ChainKind) void {
    _ = g_stats.fused_total.fetchAdd(1, .monotonic);
    _ = g_stats.fused_by_kind[@backingInt(kind)].fetchAdd(1, .monotonic);
}

pub fn recordUnfused() void {
    _ = g_stats.unfused_total.fetchAdd(1, .monotonic);
}

pub fn recordGenerated() void {
    _ = g_stats.generated_total.fetchAdd(1, .monotonic);
}

pub fn statsSnapshot() StatsSnapshot {
    var by_kind: [CHAIN_KIND_COUNT]u64 = undefined;
    for (&g_stats.fused_by_kind, 0..) |*c, i| {
        by_kind[i] = c.load(.monotonic);
    }
    return .{
        .fused_total = g_stats.fused_total.load(.monotonic),
        .unfused_total = g_stats.unfused_total.load(.monotonic),
        .generated_total = g_stats.generated_total.load(.monotonic),
        .fused_by_kind = by_kind,
    };
}

pub fn resetStats() void {
    g_stats.fused_total.store(0, .monotonic);
    g_stats.unfused_total.store(0, .monotonic);
    g_stats.generated_total.store(0, .monotonic);
    for (&g_stats.fused_by_kind) |*c| c.store(0, .monotonic);
}

/// Convert an IEEE f32 scalar to canonical target-dtype bits (round-to-nearest-even for bf16/f16).
pub fn f32ToDTypeBits(dt: ext.DType, v: f32) ?u32 {
    return switch (dt) {
        .float32 => @bitCast(v),
        .float16 => @as(u16, @bitCast(@as(f16, @floatCast(v)))),
        .bfloat16 => f32ToBf16Rne(v),
        else => null,
    };
}

pub fn f32ToBf16Rne(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        // Quiet NaN
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounded: u32 = bits +% (0x7FFF +% lsb);
    return @truncate(rounded >> 16);
}

pub fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn isScalarVal(op: Operand, dt: ext.DType, val: f32) bool {
    const want = f32ToDTypeBits(dt, val) orelse return false;
    return op == .scalar_bits and op.scalar_bits == want;
}

fn isSupportedFloat(dt: ext.DType) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

/// Match `op(a, const_val)` or `op(const_val, a)` for commutative binary ops.
fn matchCommutativeConst(n: TapeNode, expected_op: TapeOp, dt: ext.DType, val: f32) ?Operand {
    if (n.op != expected_op or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    if (isScalarVal(n.lhs, dt, val)) return rhs;
    if (isScalarVal(rhs, dt, val)) return n.lhs;
    return null;
}

/// Match `op(a, const_val)` strictly with `const_val` on the RHS (for `maximum`/`minimum`,
/// whose signed-zero and NaN tie-breaking depends on operand order).
fn matchRhsConst(n: TapeNode, expected_op: TapeOp, dt: ext.DType, val: f32) ?Operand {
    if (n.op != expected_op or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    if (isScalarVal(rhs, dt, val)) return n.lhs;
    return null;
}

/// Match `op(a, scalar)` strictly with any captured scalar constant on the RHS.
fn matchRhsAnyScalar(n: TapeNode, expected_op: TapeOp, dt: ext.DType) ?struct { lhs: Operand, bits: u32 } {
    if (n.op != expected_op or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    if (rhs == .scalar_bits) return .{ .lhs = n.lhs, .bits = rhs.scalar_bits };
    return null;
}

/// Match `op(a, scalar)` or `op(scalar, a)` for commutative binary ops, returning `a` and scalar bits.
fn matchCommutativeAnyScalar(n: TapeNode, expected_op: TapeOp, dt: ext.DType) ?struct { operand: Operand, bits: u32 } {
    if (n.op != expected_op or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    if (n.lhs == .scalar_bits and rhs != .scalar_bits) return .{ .operand = rhs, .bits = n.lhs.scalar_bits };
    if (rhs == .scalar_bits and n.lhs != .scalar_bits) return .{ .operand = n.lhs, .bits = rhs.scalar_bits };
    return null;
}

fn negateScalarBits(dt: ext.DType, bits: u32) ?u32 {
    return switch (dt) {
        .float32 => bits ^ 0x8000_0000,
        .float16, .bfloat16 => bits ^ 0x8000,
        else => null,
    };
}

/// Match `silu(a) = a * sigmoid(a)` (or `sigmoid(a) * a`). Returns `a`.
fn matchSilu(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .multiply or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;

    if (rhs == .node and rhs.node < idx) {
        const sg = nodes[rhs.node];
        if (sg.op == .sigmoid and sg.dtype == dt and sg.lhs.eql(n.lhs)) {
            return n.lhs;
        }
    }
    if (n.lhs == .node and n.lhs.node < idx) {
        const sg = nodes[n.lhs.node];
        if (sg.op == .sigmoid and sg.dtype == dt and sg.lhs.eql(rhs)) {
            return rhs;
        }
    }
    return null;
}

/// Match `nn.gelu(x) = x * (1 + erf(x / sqrt(2))) / 2` (or `* 0.5`). Returns `x`.
fn matchGelu(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;

    // Outer `/ 2` or `* 0.5`
    const mul_op: Operand = blk: {
        if (n.op == .divide and isScalarVal(rhs, dt, 2.0)) break :blk n.lhs;
        if (matchCommutativeConst(n, .multiply, dt, 0.5)) |op| break :blk op;
        return null;
    };
    if (mul_op != .node or mul_op.node >= idx) return null;
    const mn = nodes[mul_op.node];
    if (mn.op != .multiply or mn.dtype != dt) return null;
    const mrhs = mn.rhs orelse return null;

    // Try both operand orders of `x * (1 + erf(x / sqrt(2)))`.
    const pairs = [2][2]Operand{
        .{ mn.lhs, mrhs },
        .{ mrhs, mn.lhs },
    };
    for (pairs) |pair| {
        const cand_x = pair[0];
        const cand_add = pair[1];
        if (cand_add != .node or cand_add.node >= mul_op.node) continue;
        const erf_op = matchCommutativeConst(nodes[cand_add.node], .add, dt, 1.0) orelse continue;
        if (erf_op != .node or erf_op.node >= cand_add.node) continue;
        const en = nodes[erf_op.node];
        if (en.op != .erf or en.dtype != dt) continue;
        if (en.lhs != .node or en.lhs.node >= erf_op.node) continue;
        const dn = nodes[en.lhs.node];
        if (dn.op != .divide or dn.dtype != dt) continue;
        const drhs = dn.rhs orelse continue;
        if (isScalarVal(drhs, dt, 1.4142135623730951) and dn.lhs.eql(cand_x)) {
            return cand_x;
        }
    }
    return null;
}

/// Match `clip(x, -10, 10)` as `min(max(x, -10), 10)` or `max(min(x, 10), -10)`.
fn matchClip10(nodes: []const TapeNode, op: Operand, dt: ext.DType) ?Operand {
    if (op != .node or op.node >= nodes.len) return null;
    const outer = nodes[op.node];
    if (matchCommutativeConst(outer, .minimum, dt, 10.0)) |inner_op| {
        if (inner_op == .node and inner_op.node < op.node) {
            return matchCommutativeConst(nodes[inner_op.node], .maximum, dt, -10.0);
        }
    }
    if (matchCommutativeConst(outer, .maximum, dt, -10.0)) |inner_op| {
        if (inner_op == .node and inner_op.node < op.node) {
            return matchCommutativeConst(nodes[inner_op.node], .minimum, dt, 10.0);
        }
    }
    return null;
}

/// Match `u = 1 + tanh(sqrt(2 / pi) * (t + 0.044715 * t**3))`. Returns `t`.
fn matchGeluTanhCore(nodes: []const TapeNode, u_idx: u16, dt: ext.DType) ?Operand {
    if (u_idx >= nodes.len) return null;
    const th_op = matchCommutativeConst(nodes[u_idx], .add, dt, 1.0) orelse return null;
    if (th_op != .node or th_op.node >= u_idx) return null;
    const thn = nodes[th_op.node];
    if (thn.op != .tanh or thn.dtype != dt) return null;
    if (thn.lhs != .node or thn.lhs.node >= th_op.node) return null;

    const add_op = matchCommutativeConst(nodes[thn.lhs.node], .multiply, dt, 0.7978845608028654) orelse return null;
    if (add_op != .node or add_op.node >= thn.lhs.node) return null;
    const an = nodes[add_op.node];
    if (an.op != .add or an.dtype != dt) return null;
    const arhs = an.rhs orelse return null;

    const pairs = [2][2]Operand{
        .{ an.lhs, arhs },
        .{ arhs, an.lhs },
    };
    for (pairs) |pair| {
        const cand_t = pair[0];
        const cand_m1 = pair[1];
        if (cand_m1 != .node or cand_m1.node >= add_op.node) continue;
        const pow_op = matchCommutativeConst(nodes[cand_m1.node], .multiply, dt, 0.044715) orelse continue;
        if (pow_op != .node or pow_op.node >= cand_m1.node) continue;
        const pn = nodes[pow_op.node];
        if (pn.op != .power or pn.dtype != dt) continue;
        const prhs = pn.rhs orelse continue;
        if (isScalarVal(prhs, dt, 3.0) and pn.lhs.eql(cand_t)) {
            return cand_t;
        }
    }
    return null;
}

/// Match `mul(mul(0.5, a), b)` or `mul(b, mul(0.5, a))` for a fixed `b`. Returns `a`.
fn matchHalfMulWith(nodes: []const TapeNode, mul_op: Operand, expected_b: Operand, dt: ext.DType) ?Operand {
    if (mul_op != .node or mul_op.node >= nodes.len) return null;
    const n = nodes[mul_op.node];
    if (n.op != .multiply or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    const pairs = [2][2]Operand{
        .{ n.lhs, rhs },
        .{ rhs, n.lhs },
    };
    for (pairs) |pair| {
        if (!pair[1].eql(expected_b)) continue;
        if (pair[0] != .node or pair[0].node >= mul_op.node) continue;
        if (matchCommutativeConst(nodes[pair[0].node], .multiply, dt, 0.5)) |a| {
            return a;
        }
    }
    return null;
}

/// Match MLX v0.33.0 `nn.gelu_approx(x)`:
///   t = clip(x, -10, 10)
///   u = 1 + tanh(sqrt(2 / pi) * (t + 0.044715 * t**3))
///   v = stop_gradient(u)
///   return 0.5 * x * v + 0.5 * t * (u - v)
fn matchGeluApprox(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .add or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;

    const pairs = [2][2]Operand{
        .{ n.lhs, rhs },
        .{ rhs, n.lhs },
    };
    for (pairs) |pair| {
        const p1_op = pair[0];
        const p2_op = pair[1];
        if (p1_op != .node or p1_op.node >= idx) continue;
        if (p2_op != .node or p2_op.node >= idx) continue;

        // p2 = (0.5 * t) * (u - v)
        const p2 = nodes[p2_op.node];
        if (p2.op != .multiply or p2.dtype != dt) continue;
        const p2rhs = p2.rhs orelse continue;

        const p2_pairs = [2][2]Operand{
            .{ p2.lhs, p2rhs },
            .{ p2rhs, p2.lhs },
        };
        for (p2_pairs) |pp| {
            const ht_op = pp[0];
            const du_op = pp[1];
            if (ht_op != .node or ht_op.node >= p2_op.node) continue;
            if (du_op != .node or du_op.node >= p2_op.node) continue;

            const t_op = matchCommutativeConst(nodes[ht_op.node], .multiply, dt, 0.5) orelse continue;
            const du = nodes[du_op.node];
            if (du.op != .subtract or du.dtype != dt) continue;
            const v_op = du.rhs orelse continue;
            const u_op = du.lhs;
            if (u_op != .node or u_op.node >= du_op.node) continue;
            // `compile_groups` removes the stop_gradient as MLX does, which leaves v = u.
            if (!v_op.eql(u_op)) {
                if (v_op != .node or v_op.node >= du_op.node) continue;
                const vn = nodes[v_op.node];
                if (vn.op != .stop_gradient or vn.dtype != dt or !vn.lhs.eql(u_op)) continue;
            }

            // Check p1 = (0.5 * x) * v
            const x_op = matchHalfMulWith(nodes, p1_op, v_op, dt) orelse continue;
            // Check t == clip(x, -10, 10)
            const clipped_x = matchClip10(nodes, t_op, dt) orelse continue;
            if (!clipped_x.eql(x_op)) continue;
            // Check u == 1 + tanh(sqrt(2/pi) * (t + 0.044715 * t**3))
            const core_t = matchGeluTanhCore(nodes, u_op.node, dt) orelse continue;
            if (!core_t.eql(t_op)) continue;

            return x_op;
        }
    }
    return null;
}

/// Match classic `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x**3)))`.
fn matchGeluApproxPlain(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .multiply or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;

    const pairs = [2][2]Operand{
        .{ n.lhs, rhs },
        .{ rhs, n.lhs },
    };
    for (pairs) |pair| {
        const hx_op = pair[0];
        const u_op = pair[1];
        if (hx_op != .node or hx_op.node >= idx) continue;
        if (u_op != .node or u_op.node >= idx) continue;

        const x_op = matchCommutativeConst(nodes[hx_op.node], .multiply, dt, 0.5) orelse continue;
        const core_x = matchGeluTanhCore(nodes, u_op.node, dt) orelse continue;
        if (core_x.eql(x_op)) return x_op;
    }
    return null;
}

/// Match `nn.gelu_fast_approx(x) = x * sigmoid(1.702 * x)`.
fn matchGeluFastApprox(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .multiply or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;

    const pairs = [2][2]Operand{
        .{ n.lhs, rhs },
        .{ rhs, n.lhs },
    };
    for (pairs) |pair| {
        const cand_x = pair[0];
        const sg_op = pair[1];
        if (sg_op != .node or sg_op.node >= idx) continue;
        const sgn = nodes[sg_op.node];
        if (sgn.op != .sigmoid or sgn.dtype != dt) continue;
        if (sgn.lhs != .node or sgn.lhs.node >= sg_op.node) continue;
        const m_x = matchCommutativeConst(nodes[sgn.lhs.node], .multiply, dt, 1.702) orelse continue;
        if (m_x.eql(cand_x)) return cand_x;
    }
    return null;
}

/// Match `nn.softplus(x) = logaddexp(x, 0)` (const strictly on RHS).
fn matchSoftplus(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    return matchRhsConst(nodes[idx], .logaddexp, dt, 0.0);
}

/// Match `nn.relu(x) = maximum(x, 0)` (const strictly on RHS to preserve signed-zero semantics).
fn matchRelu(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    return matchRhsConst(nodes[idx], .maximum, dt, 0.0);
}

/// Match `nn.relu2(x) = square(maximum(x, 0))`.
fn matchRelu2(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .square or n.dtype != dt) return null;
    if (n.lhs != .node or n.lhs.node >= idx) return null;
    return matchRelu(nodes, n.lhs.node, dt);
}

/// Match `minimum(maximum(x, lo), hi)` with constants strictly on RHS (matching the fused kernels).
fn matchClamp(nodes: []const TapeNode, idx: u16, dt: ext.DType, lo: f32, hi: f32) ?Operand {
    if (idx >= nodes.len) return null;
    const inner_op = matchRhsConst(nodes[idx], .minimum, dt, hi) orelse return null;
    if (inner_op != .node or inner_op.node >= idx) return null;
    return matchRhsConst(nodes[inner_op.node], .maximum, dt, lo);
}

/// Match `nn.log_sigmoid(x) = -softplus(-x)`.
fn matchLogSigmoid(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .negative or n.dtype != dt) return null;
    if (n.lhs != .node or n.lhs.node >= idx) return null;
    const sp_arg = matchSoftplus(nodes, n.lhs.node, dt) orelse return null;
    if (sp_arg != .node or sp_arg.node >= n.lhs.node) return null;
    const neg = nodes[sp_arg.node];
    if (neg.op != .negative or neg.dtype != dt) return null;
    return neg.lhs;
}

/// Match `nn.softsign(x) = x / (1 + abs(x))`.
fn matchSoftsign(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .divide or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    if (rhs != .node or rhs.node >= idx) return null;
    const abs_op = matchCommutativeConst(nodes[rhs.node], .add, dt, 1.0) orelse return null;
    if (abs_op != .node or abs_op.node >= rhs.node) return null;
    const an = nodes[abs_op.node];
    if (an.op != .abs or an.dtype != dt) return null;
    if (!an.lhs.eql(n.lhs)) return null;
    return n.lhs;
}

/// Match `nn.mish(x) = x * tanh(softplus(x))`.
fn matchMish(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .multiply or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    const pairs = [2][2]Operand{ .{ n.lhs, rhs }, .{ rhs, n.lhs } };
    for (pairs) |pair| {
        const cand_x = pair[0];
        const th_op = pair[1];
        if (th_op != .node or th_op.node >= idx) continue;
        const th = nodes[th_op.node];
        if (th.op != .tanh or th.dtype != dt) continue;
        if (th.lhs != .node or th.lhs.node >= th_op.node) continue;
        const sp_x = matchSoftplus(nodes, th.lhs.node, dt) orelse continue;
        if (sp_x.eql(cand_x)) return cand_x;
    }
    return null;
}

/// Match `nn.hardswish(x) = x * minimum(maximum(x + 3, 0), 6) / 6`.
fn matchHardswish(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .divide or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    if (!isScalarVal(rhs, dt, 6.0)) return null;
    if (n.lhs != .node or n.lhs.node >= idx) return null;
    const mn = nodes[n.lhs.node];
    if (mn.op != .multiply or mn.dtype != dt) return null;
    const mrhs = mn.rhs orelse return null;
    const pairs = [2][2]Operand{ .{ mn.lhs, mrhs }, .{ mrhs, mn.lhs } };
    for (pairs) |pair| {
        const cand_x = pair[0];
        const cl_op = pair[1];
        if (cl_op != .node or cl_op.node >= n.lhs.node) continue;
        const x3_op = matchClamp(nodes, cl_op.node, dt, 0.0, 6.0) orelse continue;
        if (x3_op != .node or x3_op.node >= cl_op.node) continue;
        const inner_x = matchCommutativeConst(nodes[x3_op.node], .add, dt, 3.0) orelse continue;
        if (inner_x.eql(cand_x)) return cand_x;
    }
    return null;
}

/// Match `nn.celu(x, alpha=1.0) = maximum(x, 0) + 1.0 * (exp(minimum(x, 0) / 1.0) - 1)`.
fn matchCelu1(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    if (idx >= nodes.len) return null;
    const n = nodes[idx];
    if (n.op != .add or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    const pairs = [2][2]Operand{ .{ n.lhs, rhs }, .{ rhs, n.lhs } };
    for (pairs) |pair| {
        const pos_op = pair[0];
        const sc_op = pair[1];
        if (pos_op != .node or pos_op.node >= idx) continue;
        if (sc_op != .node or sc_op.node >= idx) continue;
        const cand_x = matchRelu(nodes, pos_op.node, dt) orelse continue;

        // `1.0 * (exp(min(x, 0) / 1.0) - 1)` or directly `(exp(min(x, 0) / 1.0) - 1)`
        const sub_idx: u16 = blk: {
            if (matchCommutativeConst(nodes[sc_op.node], .multiply, dt, 1.0)) |inner| {
                if (inner == .node and inner.node < sc_op.node) break :blk inner.node;
            }
            break :blk sc_op.node;
        };
        const sub = nodes[sub_idx];
        if (sub.op != .subtract or sub.dtype != dt) continue;
        const sub_rhs = sub.rhs orelse continue;
        if (!isScalarVal(sub_rhs, dt, 1.0)) continue;
        if (sub.lhs != .node or sub.lhs.node >= sub_idx) continue;
        const exp_n = nodes[sub.lhs.node];
        if (exp_n.op != .exp or exp_n.dtype != dt) continue;
        if (exp_n.lhs != .node or exp_n.lhs.node >= sub.lhs.node) continue;
        const div_n = nodes[exp_n.lhs.node];
        if (div_n.op != .divide or div_n.dtype != dt) continue;
        const div_rhs = div_n.rhs orelse continue;
        if (!isScalarVal(div_rhs, dt, 1.0)) continue;
        if (div_n.lhs != .node or div_n.lhs.node >= exp_n.lhs.node) continue;
        const neg_x = matchRhsConst(nodes[div_n.lhs.node], .minimum, dt, 0.0) orelse continue;
        if (neg_x.eql(cand_x)) return cand_x;
    }
    return null;
}

/// Match `hc_act(y) = silu(y / 4)`.
fn matchHcAct(nodes: []const TapeNode, idx: u16, dt: ext.DType) ?Operand {
    const t_op = matchSilu(nodes, idx, dt) orelse return null;
    if (t_op != .node or t_op.node >= idx) return null;
    const dn = nodes[t_op.node];
    if (dn.op != .divide or dn.dtype != dt) return null;
    const drhs = dn.rhs orelse return null;
    if (!isScalarVal(drhs, dt, 4.0)) return null;
    return dn.lhs;
}

const GdnGMatch = struct {
    a_dtype: ext.DType,
    a_log_dtype: ext.DType,
    in_a_log: u16,
    in_a_cand0: u16,
    in_a_cand1: u16,
};

/// Match Qwen3.5 `compute_g(A_log, a, dt_bias)`:
///   `exp(-exp(A_log.astype(float32)) * softplus(a + dt_bias))`
fn matchGdnG(nodes: []const TapeNode, root_idx: u16, ext_input_dtypes: []const ext.DType) ?GdnGMatch {
    if (root_idx >= nodes.len) return null;
    const root = nodes[root_idx];
    if (root.op != .exp or root.dtype != .float32) return null;
    if (root.lhs != .node or root.lhs.node >= root_idx) return null;
    const prod = nodes[root.lhs.node];
    if (prod.op != .multiply or prod.dtype != .float32) return null;
    const prhs = prod.rhs orelse return null;

    const pairs = [2][2]Operand{ .{ prod.lhs, prhs }, .{ prhs, prod.lhs } };
    for (pairs) |pair| {
        const ne_op = pair[0];
        const sp_op = pair[1];
        if (ne_op != .node or ne_op.node >= root.lhs.node) continue;
        if (sp_op != .node or sp_op.node >= root.lhs.node) continue;

        // Branch 1: `-exp(A_log.astype(f32))` or `-exp(A_log_f32)`
        const ne = nodes[ne_op.node];
        if (ne.op != .negative or ne.dtype != .float32) continue;
        if (ne.lhs != .node or ne.lhs.node >= ne_op.node) continue;
        const e = nodes[ne.lhs.node];
        if (e.op != .exp or e.dtype != .float32) continue;

        const a_log_id: u16 = blk: {
            if (e.lhs == .node and e.lhs.node < ne.lhs.node) {
                const cast_n = nodes[e.lhs.node];
                if (cast_n.op == .astype and cast_n.dtype == .float32 and cast_n.lhs == .input) {
                    break :blk cast_n.lhs.input;
                }
                continue;
            }
            if (e.lhs == .input) {
                if (e.lhs.input < ext_input_dtypes.len and ext_input_dtypes[e.lhs.input] == .float32) {
                    break :blk e.lhs.input;
                }
            }
            continue;
        };
        if (a_log_id >= ext_input_dtypes.len) continue;
        const a_log_dt = ext_input_dtypes[a_log_id];
        if (!isSupportedFloat(a_log_dt)) continue;

        // Branch 2: `softplus(a + dt_bias)` in `a_dt` (bf16/f16/f32), optionally wrapped in
        // `.astype(.float32)` (as in Qwen3.5 `softplus(a + dt_bias).astype(float32)`).
        const sp_idx: u16 = blk: {
            const sn = nodes[sp_op.node];
            if (sn.op == .astype and sn.dtype == .float32 and sn.lhs == .node and sn.lhs.node < sp_op.node) {
                break :blk sn.lhs.node;
            }
            break :blk sp_op.node;
        };
        const a_dt = nodes[sp_idx].dtype;
        if (!isSupportedFloat(a_dt)) continue;
        // Instantiated `(T, T_alog)` pairs: `T_alog == T` or `T_alog == .float32`.
        if (a_log_dt != a_dt and a_log_dt != .float32) continue;

        const add_op = matchSoftplus(nodes, sp_idx, a_dt) orelse continue;
        if (add_op != .node or add_op.node >= sp_idx) continue;
        const add_n = nodes[add_op.node];
        if (add_n.op != .add or add_n.dtype != a_dt) continue;
        const add_rhs = add_n.rhs orelse continue;
        const c0 = inputIdWithDType(add_n.lhs, ext_input_dtypes, a_dt) orelse continue;
        const c1 = inputIdWithDType(add_rhs, ext_input_dtypes, a_dt) orelse continue;

        return .{
            .a_dtype = a_dt,
            .a_log_dtype = a_log_dt,
            .in_a_log = a_log_id,
            .in_a_cand0 = c0,
            .in_a_cand1 = c1,
        };
    }
    return null;
}

/// Match a 2-output live graph (`root0`, `root1`) against prebuilt 2-output chains
/// (currently Qwen3.5 `_compute_g_beta`: `(compute_g(A_log, a, dt_bias), sigmoid(b))`).
pub fn matchTwoOutputChain(
    nodes: []const TapeNode,
    root0: u16,
    root1: u16,
    ext_input_dtypes: []const ext.DType,
) ?TwoOutputMatch {
    const orders = [2][2]u16{ .{ root0, root1 }, .{ root1, root0 } };
    for (orders) |ord| {
        const g_idx = ord[0];
        const b_idx = ord[1];
        if (b_idx >= nodes.len) continue;
        const gm = matchGdnG(nodes, g_idx, ext_input_dtypes) orelse continue;
        const bn = nodes[b_idx];
        if (bn.op != .sigmoid or bn.dtype != gm.a_dtype) continue;
        const in_b = inputIdWithDType(bn.lhs, ext_input_dtypes, gm.a_dtype) orelse continue;
        return .{
            .kind = .gdn_g_beta,
            .dtype = gm.a_dtype,
            .a_log_dtype = gm.a_log_dtype,
            .g_root = g_idx,
            .beta_root = b_idx,
            .in_a_log = gm.in_a_log,
            .in_a_cand0 = gm.in_a_cand0,
            .in_a_cand1 = gm.in_a_cand1,
            .in_b = in_b,
        };
    }
    return null;
}

fn inputIdWithDType(op: Operand, ext_input_dtypes: []const ext.DType, dt: ext.DType) ?u16 {
    if (op != .input) return null;
    const id = op.input;
    if (id >= ext_input_dtypes.len) return null;
    if (ext_input_dtypes[id] != dt) return null;
    return id;
}

/// Match Qwen3.5 GDN gated-RMSNorm: `(silu(z.astype(float32)) * y.astype(float32)).astype(T)`
/// (either operand order on the outer f32 multiply; `T` in `{bf16, f16}`).
fn matchSwigluF32(nodes: []const TapeNode, root_idx: u16, ext_input_dtypes: []const ext.DType) ?MatchResult {
    if (root_idx >= nodes.len) return null;
    const root = nodes[root_idx];
    if (root.op != .astype) return null;
    const dt = root.dtype;
    if (dt != .bfloat16 and dt != .float16) return null;
    if (root.lhs != .node or root.lhs.node >= root_idx) return null;
    const mul_idx = root.lhs.node;
    const mul = nodes[mul_idx];
    if (mul.op != .multiply or mul.dtype != .float32) return null;
    const rhs = mul.rhs orelse return null;

    const pairs = [2][2]Operand{ .{ mul.lhs, rhs }, .{ rhs, mul.lhs } };
    for (pairs) |pair| {
        const act_op = pair[0];
        const y_op = pair[1];
        if (act_op != .node or act_op.node >= mul_idx) continue;
        if (y_op != .node or y_op.node >= mul_idx) continue;

        const g_op = matchSilu(nodes, act_op.node, .float32) orelse continue;
        if (g_op != .node or g_op.node >= act_op.node) continue;
        const z_cast = nodes[g_op.node];
        if (z_cast.op != .astype or z_cast.dtype != .float32) continue;
        const in0 = inputIdWithDType(z_cast.lhs, ext_input_dtypes, dt) orelse continue;

        const y_cast = nodes[y_op.node];
        if (y_cast.op != .astype or y_cast.dtype != .float32) continue;
        const in1 = inputIdWithDType(y_cast.lhs, ext_input_dtypes, dt) orelse continue;

        return .{ .kind = .swiglu_f32, .dtype = dt, .in0 = in0, .in1 = in1 };
    }
    return null;
}

/// Match GPT-OSS / MiniMax `SwigluOAI(gate, x, alpha, limit)`:
///   gate_cl = minimum(gate, limit)                (strict RHS scalar)
///   x_cl    = minimum(maximum(x, -limit), limit)  (strict RHS scalars matching `±limit`)
///   return (x_cl + 1.0) * (gate_cl * sigmoid(alpha * gate_cl))
/// Captures `alpha`, `limit`, and `-limit` as target-dtype scalar bits from the graph.
fn matchSwigluOai(nodes: []const TapeNode, root_idx: u16, ext_input_dtypes: []const ext.DType) ?MatchResult {
    if (root_idx >= nodes.len) return null;
    const root = nodes[root_idx];
    const dt = root.dtype;
    if (!isSupportedFloat(dt) or root.op != .multiply) return null;
    const rhs = root.rhs orelse return null;

    const pairs = [2][2]Operand{ .{ root.lhs, rhs }, .{ rhs, root.lhs } };
    for (pairs) |pair| {
        const xp1_op = pair[0];
        const glu_op = pair[1];
        if (xp1_op != .node or xp1_op.node >= root_idx) continue;
        if (glu_op != .node or glu_op.node >= root_idx) continue;

        // x branch: (minimum(maximum(x, -limit), limit) + 1.0)
        const x_cl_op = matchCommutativeConst(nodes[xp1_op.node], .add, dt, 1.0) orelse continue;
        if (x_cl_op != .node or x_cl_op.node >= xp1_op.node) continue;
        const x_min = matchRhsAnyScalar(nodes[x_cl_op.node], .minimum, dt) orelse continue;
        if (x_min.lhs != .node or x_min.lhs.node >= x_cl_op.node) continue;
        const x_max = matchRhsAnyScalar(nodes[x_min.lhs.node], .maximum, dt) orelse continue;
        const expected_neg = negateScalarBits(dt, x_min.bits) orelse continue;
        if (x_max.bits != expected_neg) continue;
        const in1 = inputIdWithDType(x_max.lhs, ext_input_dtypes, dt) orelse continue;

        // gate branch: g_cl * sigmoid(alpha * g_cl), where g_cl = minimum(gate, limit)
        const glu = nodes[glu_op.node];
        if (glu.op != .multiply or glu.dtype != dt) continue;
        const grhs = glu.rhs orelse continue;
        const g_pairs = [2][2]Operand{ .{ glu.lhs, grhs }, .{ grhs, glu.lhs } };
        for (g_pairs) |gp| {
            const g_cl_op = gp[0];
            const sg_op = gp[1];
            if (g_cl_op != .node or g_cl_op.node >= glu_op.node) continue;
            if (sg_op != .node or sg_op.node >= glu_op.node) continue;
            const sgn = nodes[sg_op.node];
            if (sgn.op != .sigmoid or sgn.dtype != dt) continue;
            if (sgn.lhs != .node or sgn.lhs.node >= sg_op.node) continue;
            const ag = matchCommutativeAnyScalar(nodes[sgn.lhs.node], .multiply, dt) orelse continue;
            if (!ag.operand.eql(g_cl_op)) continue;

            const g_min = matchRhsAnyScalar(nodes[g_cl_op.node], .minimum, dt) orelse continue;
            if (g_min.bits != x_min.bits) continue;
            const in0 = inputIdWithDType(g_min.lhs, ext_input_dtypes, dt) orelse continue;

            return .{
                .kind = .swiglu_oai,
                .dtype = dt,
                .in0 = in0,
                .in1 = in1,
                .scalar0_bits = ag.bits,
                .scalar1_bits = g_min.bits,
                .scalar2_bits = x_max.bits,
            };
        }
    }
    return null;
}

/// Match a single live output root `root_idx` against the prebuilt chain table.
/// Returns `null` if the graph rooted at `root_idx` is not in the table or mixes dtypes.
pub fn matchChain(
    nodes: []const TapeNode,
    root_idx: u16,
    ext_input_dtypes: []const ext.DType,
) ?MatchResult {
    if (root_idx >= nodes.len) return null;
    const dt = nodes[root_idx].dtype;
    if (!isSupportedFloat(dt)) return null;

    // 1-input activations
    if (matchSilu(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .silu, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchGelu(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .gelu, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchGeluApprox(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .gelu_approx, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchGeluApproxPlain(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .gelu_approx_plain, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchGeluFastApprox(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .gelu_fast_approx, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchHcAct(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .hc_act, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchCelu1(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .celu1, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchHardswish(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .hardswish, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchMish(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .mish, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchSoftsign(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .softsign, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchLogSigmoid(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .log_sigmoid, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchRelu2(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .relu2, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchClamp(nodes, root_idx, dt, 0.0, 6.0)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .relu6, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchClamp(nodes, root_idx, dt, -1.0, 1.0)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .hard_tanh, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchRelu(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .relu, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchSoftplus(nodes, root_idx, dt)) |op| {
        if (inputIdWithDType(op, ext_input_dtypes, dt)) |in0| {
            return .{ .kind = .softplus, .dtype = dt, .in0 = in0 };
        }
    }
    if (matchGdnG(nodes, root_idx, ext_input_dtypes)) |gm| {
        return .{
            .kind = .gdn_g,
            .dtype = gm.a_dtype,
            .in0 = gm.in_a_log,
            .in1 = gm.in_a_cand0,
            .in2 = gm.in_a_cand1,
            .aux_dtype = gm.a_log_dtype,
        };
    }
    if (matchSwigluF32(nodes, root_idx, ext_input_dtypes)) |sf| {
        return sf;
    }
    if (matchSwigluOai(nodes, root_idx, ext_input_dtypes)) |so| {
        return so;
    }

    // 2-input gated activations: `act(gate) * x` or `x * act(gate)`
    const root = nodes[root_idx];
    if (root.op == .multiply) {
        const rhs = root.rhs orelse return null;
        const pairs = [2][2]Operand{
            .{ root.lhs, rhs },
            .{ rhs, root.lhs },
        };
        for (pairs) |pair| {
            const act_op = pair[0];
            const x_op = pair[1];
            if (act_op != .node or act_op.node >= root_idx) continue;
            const in1 = inputIdWithDType(x_op, ext_input_dtypes, dt) orelse continue;

            if (matchSilu(nodes, act_op.node, dt)) |g_op| {
                if (inputIdWithDType(g_op, ext_input_dtypes, dt)) |in0| {
                    return .{ .kind = .swiglu, .dtype = dt, .in0 = in0, .in1 = in1 };
                }
            }
            if (matchGeluApprox(nodes, act_op.node, dt)) |g_op| {
                if (inputIdWithDType(g_op, ext_input_dtypes, dt)) |in0| {
                    return .{ .kind = .geglu, .dtype = dt, .in0 = in0, .in1 = in1 };
                }
            }
            if (matchGeluApproxPlain(nodes, act_op.node, dt)) |g_op| {
                if (inputIdWithDType(g_op, ext_input_dtypes, dt)) |in0| {
                    return .{ .kind = .geglu_plain, .dtype = dt, .in0 = in0, .in1 = in1 };
                }
            }
            if (matchGelu(nodes, act_op.node, dt)) |g_op| {
                if (inputIdWithDType(g_op, ext_input_dtypes, dt)) |in0| {
                    return .{ .kind = .geglu_exact, .dtype = dt, .in0 = in0, .in1 = in1 };
                }
            }
            if (matchGeluFastApprox(nodes, act_op.node, dt)) |g_op| {
                if (inputIdWithDType(g_op, ext_input_dtypes, dt)) |in0| {
                    return .{ .kind = .geglu_fast, .dtype = dt, .in0 = in0, .in1 = in1 };
                }
            }
        }
    }

    return null;
}
