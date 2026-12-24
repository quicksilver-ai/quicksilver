// SPDX-License-Identifier: Apache-2.0
//! Finds, in the eager `mlx_*` stream, operations that one fused kernel can do, and gives the order window a stand-by for
//! them (`order_window.zig` decides whether it is sent): `gelu_approx(a)` and its product with `b`. The fused kernel is the
//! one that `mx.compile` gets for that chain, and has the bits of the separate ones.
//!
//! When 64 gelus in a row were not multiplied, only one in 64 is still looked at.
//!
//! The fused pipeline is compiled on another thread the first time the pattern is seen. The operations go out separately
//! until it is there. The stream's mutex covers all state here.

const std = @import("std");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const mlx = @import("api.zig");
const order_window = @import("order_window.zig");
const stock_binary = @import("stock_binary.zig");
const stock_unary = @import("stock_unary.zig");

/// Rows at which the fused kernel was measured faster than the two. MLP: 2560 -> 10240. Other sizes were not measured.
const GELU_ROWS = [_]u32{ 1, 512, 2048 };

/// Gelus in a row that were not multiplied, after which the pattern counts as gone from the program.
const PATIENCE = 64;

fn worthwhile(misses: u32) bool {
    return misses <= PATIENCE or misses % PATIENCE == 0;
}

fn measured(y: ext.Tensor) bool {
    if (y.ndim == 0) return false;
    const width: u64 = @intCast(y.shape[y.ndim - 1]);
    if (width == 0) return false;
    const n = y.elemCount() / width;
    for (GELU_ROWS) |r| if (r == n) return true;
    return false;
}

// ── gelu * b ───────────────────────────────────────────────────────────────────

/// Gelus since the last one that was multiplied.
var g_gelu_misses: u32 = 0;

const Gelu = struct { id: u32 = 0, x: ext.Tensor = undefined };
var g_gelus: [4]Gelu = @splat(.{});

/// After `out = gelu_approx(x)` was encoded with `plan`: the id of its result, which the caller
/// puts on the result's array. 0 if it is not followed.
pub fn noteGelu(enc: *const ext.Encoder, plan: *const stock_unary.UnaryPlan, x: ext.Tensor, out: ext.Tensor) u32 {
    if (plan.dt != .bfloat16 and plan.dt != .float16) return 0;
    if (!x.isRowContiguous() or plan.total != out.elemCount() or !measured(out)) return 0;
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
