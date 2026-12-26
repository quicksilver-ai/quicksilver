// SPDX-License-Identifier: Apache-2.0
//! Finds the arrays of the `mlx_*` layer that hold a KV cache, so that they get page-exact buffers (`MemPool.acquireExact`)
//! instead of a pool class up to 50% larger (#1514).
//!
//! The MLX API does not say what an array is for. These rules read it from what KV caches do (mlx-lm, mlx-vlm, oMLX):
//! - `born`: a slice update writes into a zero fill nobody has read yet. `KVCache` starts this way, and a batch cache that
//!   is merged from several requests.
//! - `grow`: a concatenate whose last input is such a zero fill (`concatenate([keys, zeros])`), or whose input is KV.
//! - `rows`: whole rows of a KV array are picked (`keys[batch_indices]`), when requests leave a batch.
//! - `pad`: a whole KV array is padded.
//! - `copy`: a whole KV array is copied before a write, or any operation reads one and gives an array of its shape and dtype,
//!   such as the roll that lines up the rows of a batch. A copy of a part of one is a temporary.
//!
//! An operation that matches a rule opens a scope; the one place that allocates outputs asks the scope. Results under
//! `MIN_BYTES` stay in the pool. A wrong match changes no value, but it takes new pages each time
//! it happens, where the pool could reuse a buffer. `QUICKSILVER_KV_EXACT=0` turns the rules off.

const std = @import("std");
const types = @import("quicksilver").types;

/// The pool wastes at most half of this below it.
pub const MIN_BYTES: usize = 1024 * 1024;

pub const Rule = enum(u8) { born, grow, rows, pad, copy };
const N_RULES = @typeInfo(Rule).@"enum".field_names.len;

threadlocal var tls_rule: ?Rule = null;

/// Outputs allocated until `leave` are KV if `rule` is not null. Returns what `leave` must restore.
pub fn enter(rule: ?Rule) ?Rule {
    const saved = tls_rule;
    tls_rule = rule;
    return saved;
}

pub fn leave(saved: ?Rule) void {
    tls_rule = saved;
}

/// The open rule. It is closed until `leave`, so that work an operation needs first, such as a lazy input, does not get it.
pub fn take() ?Rule {
    return enter(null);
}

var g_allocs: [N_RULES]std.atomic.Value(u64) = @splat(.init(0));
var g_bytes: std.atomic.Value(u64) = .init(0);

pub fn allocs(rule: Rule) u64 {
    return g_allocs[@intFromEnum(rule)].load(.monotonic);
}

pub fn allocBytes() u64 {
    return g_bytes.load(.monotonic);
}

/// Counts one KV allocation. With `QUICKSILVER_KV_TRACE=1` it also writes one line to stderr.
pub fn note(rule: Rule, dims: []const i32, dt: types.DType, need: usize, taken: usize, class: usize, trace: bool) void {
    _ = g_allocs[@intFromEnum(rule)].fetchAdd(1, .monotonic);
    _ = g_bytes.fetchAdd(taken, .monotonic);
    if (!trace) return;
    const mib = 1024.0 * 1024.0;
    std.debug.print("[kv-alloc] {s} {s}{any} need {d:.2} MiB, taken {d:.2}, the pool would take {d:.2}\n", .{
        @tagName(rule), @tagName(dt), dims, @as(f64, @floatFromInt(need)) / mib, @as(f64, @floatFromInt(taken)) / mib, @as(f64, @floatFromInt(class)) / mib,
    });
}

/// One line for a pool output of `MIN_BYTES` or more that reads a KV array: the place to look when a cache is missed.
pub fn traceReader(from: []const i32, dims: []const i32, dt: types.DType) void {
    std.debug.print("[kv-alloc] pool {s}{any} from KV {any}\n", .{ @tagName(dt), dims, from });
}
