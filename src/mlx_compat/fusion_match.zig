// SPDX-License-Identifier: Apache-2.0
//! Finds, in the eager `mlx_*` stream, operations that one fused kernel can do, and gives the order window a stand-by for
//! them (`order_window.zig` decides whether it is sent). Both fused kernels give the bits of the separate ones:
//! - the 4-bit matmuls `gate` and `up` with the same x, and the SwiGLU of their results (`stock_fused_qmm.zig`);
//! - `gelu_approx(a)` and its product with `b`: the kernel that `mx.compile` gets for that chain.
//!
//! A program that never does this pays one test per matmul. Matmuls are followed only after it ran a SwiGLU. When 64
//! SwiGLUs or gelus in a row were not part of a pattern, only one in 64 is still looked at.
//!
//! A fused pipeline is compiled on another thread the first time its pattern is seen. The operations go out separately
//! until it is there. The stream's mutex covers all state here.

const std = @import("std");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const mlx = @import("api.zig");
const order_window = @import("order_window.zig");
const stock_binary = @import("stock_binary.zig");
const stock_fused_qmm = @import("stock_fused_qmm.zig");
const stock_route = @import("stock_route.zig");
const stock_unary = @import("stock_unary.zig");

/// Rows at which a pattern is fused: where the fused kernel was measured faster, and no model was slower with it.
/// Off: the kernel wins at 1 and 2048 rows, but Llama 3.2 3B decodes a short prompt 1.1% slower with it (4K: 0.9% faster).
const SWIGLU_ROWS = [_]u32{};
/// MLP: 2560 -> 10240.
const GELU_ROWS = [_]u32{ 1, 512, 2048 };

/// For the tests of the pattern that is off.
pub var swiglu_rows_for_test: []const u32 = &SWIGLU_ROWS;

fn swigluRows() []const u32 {
    return if (comptime @import("builtin").is_test) swiglu_rows_for_test else &SWIGLU_ROWS;
}

/// Activations in a row that were not part of a pattern, after which it counts as gone from the program.
const PATIENCE = 64;
/// Matmuls to follow after a SwiGLU: more than a layer has before the next one.
const MATMULS = 16;

fn worthwhile(misses: u32) bool {
    return misses <= PATIENCE or misses % PATIENCE == 0;
}

fn measured(rows: []const u32, y: ext.Tensor) bool {
    if (y.ndim == 0) return false;
    const width: u64 = @intCast(y.shape[y.ndim - 1]);
    if (width == 0) return false;
    const n = y.elemCount() / width;
    for (rows) |r| if (r == n) return true;
    return false;
}

// ── gate + up + SwiGLU ─────────────────────────────────────────────────────────

/// Matmuls still to be followed.
var g_matmul_credit: u32 = 0;
/// SwiGLUs since the last one of two followed matmuls.
var g_swiglu_misses: u32 = 0;

/// The followed matmuls, by `id % len`.
const Matmul = struct {
    id: u32 = 0,
    plan: stock_route.QmmPlan = undefined,
    x: ext.Tensor = undefined,
    weights: stock_fused_qmm.Weights = undefined,
    m: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
};
var g_matmuls: [32]Matmul = @splat(.{});

/// After a matmul was encoded: the id of its result, which the caller puts on the result's array. 0 if it is not followed.
pub inline fn noteMatmul(enc: *const ext.Encoder, plan: *const stock_route.QmmPlan, x: ext.Tensor, w: ext.Tensor, scales: ext.Tensor, biases: ext.Tensor, m: u32, n: i32, k: i32) u32 {
    if (g_matmul_credit == 0) return 0;
    if (plan.bits != 4 or plan.group_size != 64 or plan.mode != .affine) return 0;
    if (std.mem.indexOfScalar(u32, swigluRows(), m) == null) return 0;
    return followMatmul(enc, plan, x, .{ .w = w, .scales = scales, .biases = biases }, m, n, k);
}

noinline fn followMatmul(enc: *const ext.Encoder, plan: *const stock_route.QmmPlan, x: ext.Tensor, w: stock_fused_qmm.Weights, m: u32, n: i32, k: i32) u32 {
    const window = order_window.forEncoder(enc) orelse return 0;
    if (stock_fused_qmm.kernelFor(plan) == null) return 0;
    const id = window.tagValue();
    if (id == 0) return 0;
    g_matmul_credit -= 1;
    g_matmuls[id % g_matmuls.len] = .{ .id = id, .plan = plan.*, .x = x, .weights = w, .m = m, .n = @intCast(n), .k = @intCast(k) };
    return id;
}

/// After `out = silu(gate) * up` was encoded. `gate` and `up` are ids from `noteMatmul`, or 0.
pub fn noteSwiglu(ctx: *root.Context, enc: *ext.Encoder, gate: u32, up: u32, out: ext.Tensor) void {
    if (!measured(swigluRows(), out)) return;
    g_swiglu_misses = if (gate != 0 and up != 0) 0 else g_swiglu_misses +% 1;
    if (worthwhile(g_swiglu_misses)) g_matmul_credit = MATMULS;
    if (g_swiglu_misses != 0) return;
    const window = order_window.forEncoder(enc) orelse return;
    const g = &g_matmuls[gate % g_matmuls.len];
    const u = &g_matmuls[up % g_matmuls.len];
    if (g.id != gate or u.id != up) return;
    if (g.m != u.m or g.n != u.n or g.k != u.k or !std.mem.eql(u8, g.plan.kernel_name.slice(), u.plan.kernel_name.slice())) return;
    if (g.x.mtlBuf() == null or g.x.mtlBuf() != u.x.mtlBuf() or g.x.byteOffset() != u.x.byteOffset()) return;
    const kernel = stock_fused_qmm.kernelFor(&g.plan) orelse return;
    if (!pipelineReady(ctx, stock_fused_qmm.pipelineKey(kernel) orelse return)) return;
    if (!window.beginAlt(enc, &.{ gate, up })) return;
    const count = enc.dispatch_count;
    const ok = if (stock_fused_qmm.encode(ctx, enc, &g.plan, g.x, g.weights, u.weights, out, g.m, g.n, g.k)) true else |_| false;
    endAlt(window, enc, count, ok);
}

// ── gelu * b ───────────────────────────────────────────────────────────────────

/// Gelus since the last one that was multiplied.
var g_gelu_misses: u32 = 0;

const Gelu = struct { id: u32 = 0, x: ext.Tensor = undefined };
var g_gelus: [4]Gelu = @splat(.{});

/// After `out = gelu_approx(x)` was encoded with `plan`: the id of its result, as for `noteMatmul`.
pub fn noteGelu(enc: *const ext.Encoder, plan: *const stock_unary.UnaryPlan, x: ext.Tensor, out: ext.Tensor) u32 {
    if (plan.dt != .bfloat16 and plan.dt != .float16) return 0;
    if (!x.isRowContiguous() or plan.total != out.elemCount() or !measured(&GELU_ROWS, out)) return 0;
    g_gelu_misses +%= 1;
    if (!worthwhile(g_gelu_misses)) return 0;
    const window = order_window.forEncoder(enc) orelse return 0;
    const id = window.tagValue();
    if (id != 0) g_gelus[id % g_gelus.len] = .{ .id = id, .x = x };
    return id;
}

/// After `out = a * b` was encoded, both of the size of `out`. `gelu` is the id of `a` from `noteGelu`. The product
/// `b * a` is not matched: with two NaNs the order of the operands can show in the result.
pub fn noteMultiply(ctx: *root.Context, enc: *ext.Encoder, gelu: u32, b: ext.Tensor, out: ext.Tensor) void {
    const window = order_window.forEncoder(enc) orelse return;
    const g = &g_gelus[gelu % g_gelus.len];
    const n = out.elemCount();
    if (g.id != gelu or g.x.dtype != out.dtype or g.x.elemCount() != n or !b.isRowContiguous() or b.elemCount() != n) return;
    const size = std.math.cast(i32, n) orelse return;
    const flat: stock_binary.ArrayLayout = .{ .data_size = @intCast(n), .contiguous = true, .row_contiguous = true, .col_contiguous = false };
    const plan = stock_binary.planBinary(.fused_geglu, out.dtype, 1, &.{size}, &.{1}, &.{1}, flat, flat, @intCast(n)) orelse return;
    g_gelu_misses = 0;
    if (!pipelineReady(ctx, stock_binary.pipelineKey(.fused_geglu, &plan))) return;
    if (!window.beginAlt(enc, &.{gelu})) return;
    const count = enc.dispatch_count;
    const ok = if (stock_binary.encodeBinary(ctx, enc, g.x, b, out, plan)) true else |_| false;
    endAlt(window, enc, count, ok);
}

/// The commit rule counts the separate operations, whether they are sent or not: `count` is the count before the stand-by.
fn endAlt(window: *order_window.Window, enc: *ext.Encoder, count: u32, ok: bool) void {
    enc.dispatch_count = count;
    window.endAlt(enc, ok);
}

// ── Pipelines ──────────────────────────────────────────────────────────────────

/// Pipelines that were asked for, so that a kernel that does not compile is not tried again.
const Asked = struct { ctx_id: u64, key: u64 };
var g_asked: [16]Asked = undefined;
var g_n_asked: usize = 0;

fn pipelineReady(ctx: *root.Context, key: root.PipelineCache.StaticKey) bool {
    if (ctx.pipelines.findStatic(ctx.dev, .msl, key) != null) return true;
    const asked: Asked = .{ .ctx_id = ctx.id, .key = root.PipelineCache.hashStaticKey(ctx.dev.vt.kind, .msl, key.source, key.name, key.math_mode) };
    for (g_asked[0..g_n_asked]) |a| if (a.ctx_id == asked.ctx_id and a.key == asked.key) return false;
    // Another context is a runtime that is gone.
    if (g_n_asked > 0 and g_asked[0].ctx_id != ctx.id) g_n_asked = 0;
    if (g_n_asked == g_asked.len) return false;
    g_asked[g_n_asked] = asked;
    g_n_asked += 1;
    mlx.compileInBackground(key);
    return false;
}
