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
    negative,
    square,
    stop_gradient,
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
    // 1-input activations
    silu,
    gelu,
    gelu_approx,
    gelu_approx_plain,
    gelu_fast_approx,
    // 2-input gated activations (in0 = gate, in1 = x)
    swiglu,
    swiglu_oai,
    geglu,
    geglu_plain,
    geglu_exact,
    geglu_fast,

    pub fn isBinary(self: ChainKind) bool {
        return switch (self) {
            .silu, .gelu, .gelu_approx, .gelu_approx_plain, .gelu_fast_approx => false,
            .swiglu, .swiglu_oai, .geglu, .geglu_plain, .geglu_exact, .geglu_fast => true,
        };
    }

    pub fn stockUnaryOpName(self: ChainKind) ?[]const u8 {
        return switch (self) {
            .silu => "FusedSilu",
            .gelu => "FusedGelu",
            .gelu_approx => "FusedGeluApprox",
            .gelu_approx_plain => "FusedGeluApproxPlain",
            .gelu_fast_approx => "FusedGeluFastApprox",
            else => null,
        };
    }

    pub fn stockBinaryOp(self: ChainKind) ?stock_binary.BinaryOp {
        return switch (self) {
            .swiglu => .fused_swiglu,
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
    scalar0_bits: u32 = 0,
    scalar1_bits: u32 = 0,
    scalar2_bits: u32 = 0,
};

pub const CHAIN_KIND_COUNT: usize = @typeInfo(ChainKind).@"enum".field_names.len;

pub const StatsSnapshot = struct {
    fused_total: u64,
    unfused_total: u64,
    fused_by_kind: [CHAIN_KIND_COUNT]u64,
};

const StatsAtomic = struct {
    fused_total: std.atomic.Value(u64) = .init(0),
    unfused_total: std.atomic.Value(u64) = .init(0),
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

pub fn statsSnapshot() StatsSnapshot {
    var by_kind: [CHAIN_KIND_COUNT]u64 = undefined;
    for (&g_stats.fused_by_kind, 0..) |*c, i| {
        by_kind[i] = c.load(.monotonic);
    }
    return .{
        .fused_total = g_stats.fused_total.load(.monotonic),
        .unfused_total = g_stats.unfused_total.load(.monotonic),
        .fused_by_kind = by_kind,
    };
}

pub fn resetStats() void {
    g_stats.fused_total.store(0, .monotonic);
    g_stats.unfused_total.store(0, .monotonic);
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
            if (v_op != .node or v_op.node >= du_op.node) continue;

            const vn = nodes[v_op.node];
            if (vn.op != .stop_gradient or vn.dtype != dt or !vn.lhs.eql(u_op)) continue;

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

fn inputIdWithDType(op: Operand, ext_input_dtypes: []const ext.DType, dt: ext.DType) ?u16 {
    if (op != .input) return null;
    const id = op.input;
    if (id >= ext_input_dtypes.len) return null;
    if (ext_input_dtypes[id] != dt) return null;
    return id;
}

fn matchRhsAnyScalar(n: TapeNode, expected_op: TapeOp, dt: ext.DType) ?struct { lhs: Operand, bits: u32 } {
    if (n.op != expected_op or n.dtype != dt) return null;
    const rhs = n.rhs orelse return null;
    if (rhs == .scalar_bits) return .{ .lhs = n.lhs, .bits = rhs.scalar_bits };
    return null;
}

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

        const x_cl_op = matchCommutativeConst(nodes[xp1_op.node], .add, dt, 1.0) orelse continue;
        if (x_cl_op != .node or x_cl_op.node >= xp1_op.node) continue;
        const x_min = matchRhsAnyScalar(nodes[x_cl_op.node], .minimum, dt) orelse continue;
        if (x_min.lhs != .node or x_min.lhs.node >= x_cl_op.node) continue;
        const x_max = matchRhsAnyScalar(nodes[x_min.lhs.node], .maximum, dt) orelse continue;
        const expected_neg = negateScalarBits(dt, x_min.bits) orelse continue;
        if (x_max.bits != expected_neg) continue;
        const in1 = inputIdWithDType(x_max.lhs, ext_input_dtypes, dt) orelse continue;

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
