// SPDX-License-Identifier: Apache-2.0
//! Single owner of eager command-buffer dispatch-coalescing thresholds (`FlushPolicy`).
//!
//! Consolidates all eager CB flush thresholds behind one validated struct matching production
//! defaults (`48 / 2048 / 64 / 4096 / 64`, heavy-op threshold `4 Mi` elements).
//! In-flight command-buffer count bounds live exclusively in the stream inflight ring and
//! `HoldContext.waitForCapacity()` (zero inflight-count fields here).

const types = @import("types.zig");

const Error = types.Error;

/// Element-count threshold at or above which an op marks its command buffer as
/// carrying heavy/prefill work (`4 Mi` elements).
pub const HEAVY_OP_ELEM_THRESHOLD: usize = FlushPolicy.HEAVY_OP_ELEM_THRESHOLD;

/// Returns true iff an op touching `elem_count` elements counts as heavy/prefill work.
pub const isHeavyOp = FlushPolicy.isHeavyOp;

pub const FlushPolicy = struct {
    pub const MIN_DECODE_DISPATCHES: u32 = 1;
    pub const MAX_DECODE_DISPATCHES: u32 = 8192;
    pub const MAX_DIRECT_EARLY_KICK: u32 = 4096;
    pub const HEAVY_OP_ELEM_THRESHOLD: usize = 4 * 1024 * 1024;

    /// Eager non-heavy, non-graph CB dispatch threshold.
    decode_dispatches: u32 = 48,
    /// Precompiled NativeGraph replay CB threshold.
    graph_dispatches: u32 = 2048,
    /// First-CB early-kick threshold for heavy/prefill work.
    prefill_early_kick_dispatches: u32 = 64,
    /// Steady-state CB threshold for heavy/prefill work.
    prefill_dispatches: u32 = 4096,
    /// First-CB early-kick threshold for NativeDirectSession.
    direct_early_kick_dispatches: u32 = 64,

    /// The chip's limits for stock MLX's commit rule, which `shouldFlush` applies when they are set.
    mlx: ?MlxLimits = null,

    pub const defaults: FlushPolicy = .{};

    /// Limits of stock MLX 0.33.0's `CommandEncoder::needs_commit` (`metal/device.cpp:598-603`).
    pub const MlxLimits = struct {
        /// `max_ops_per_buffer`: GPU dispatches.
        dispatches: u32,
        /// `max_mb_per_buffer`. Stock sums `array::data_size()`, which counts elements, so the unit is
        /// Mi elements of the distinct buffers bound, not MB.
        mi_elems: u32,
    };

    /// The defaults with stock's per-chip limits (`metal/device.cpp:745-767`): 50 on Max and Ultra, 40 on the others.
    pub fn forChip(is_max_or_ultra: bool) FlushPolicy {
        const limit: u32 = if (is_max_or_ultra) 50 else 40;
        return .{ .mlx = .{ .dispatches = limit, .mi_elems = limit } };
    }

    pub fn isHeavyOp(elem_count: usize) bool {
        return elem_count >= FlushPolicy.HEAVY_OP_ELEM_THRESHOLD;
    }

    pub fn validate(self: FlushPolicy) Error!void {
        if (self.decode_dispatches < MIN_DECODE_DISPATCHES or
            self.decode_dispatches > MAX_DECODE_DISPATCHES)
            return Error.InvalidShape;
        if (self.graph_dispatches == 0) return Error.InvalidShape;
        if (self.prefill_dispatches == 0) return Error.InvalidShape;
        if (self.prefill_early_kick_dispatches > self.prefill_dispatches) return Error.InvalidShape;
        if (self.direct_early_kick_dispatches > MAX_DIRECT_EARLY_KICK) return Error.InvalidShape;
    }

    /// Return a validated copy with `decode_dispatches` overridden for
    /// `qs_mlx_set_stream_cb_dispatches`:
    /// - `0` restores `defaults.decode_dispatches` (`48`).
    /// - Non-zero clamps to `[MIN_DECODE_DISPATCHES (1), MAX_DECODE_DISPATCHES (8192)]`.
    /// Any threshold but the default also replaces the MLX rule. All other fields remain untouched.
    pub fn withDecodeOverride(self: FlushPolicy, max_dispatches: u32) Error!FlushPolicy {
        var next = self;
        next.decode_dispatches = if (max_dispatches == 0)
            defaults.decode_dispatches
        else if (max_dispatches > MAX_DECODE_DISPATCHES)
            MAX_DECODE_DISPATCHES
        else
            max_dispatches;
        try next.validate();
        return next;
    }

    /// Single dispatch-limit selector replacing per-stream threshold fields.
    pub fn limitFor(
        self: FlushPolicy,
        cb_has_heavy_op: bool,
        prefill_early_kicked: bool,
        cb_has_graph_replay: bool,
    ) u32 {
        if (cb_has_heavy_op) {
            if (!prefill_early_kicked and self.prefill_early_kick_dispatches > 0) {
                return self.prefill_early_kick_dispatches;
            }
            return self.prefill_dispatches;
        }
        if (cb_has_graph_replay) {
            return self.graph_dispatches;
        }
        return self.decode_dispatches;
    }

    /// True when the stream commits by stock MLX's rule: no dispatch override is set.
    pub fn usesMlxRule(self: FlushPolicy) bool {
        return self.mlx != null and self.decode_dispatches == defaults.decode_dispatches;
    }

    /// Unified eager-CB flush predicate. `pending_elems` counts the elements of the distinct buffers the
    /// open CB binds; only the MLX rule reads it. A CB with a graph replay keeps the graph threshold.
    pub fn shouldFlush(
        self: FlushPolicy,
        pending_dispatches: u32,
        pending_elems: u64,
        cb_has_heavy_op: bool,
        prefill_early_kicked: bool,
        cb_has_graph_replay: bool,
    ) bool {
        if (self.usesMlxRule() and !cb_has_graph_replay) {
            const m = self.mlx.?;
            return pending_dispatches > m.dispatches or (pending_elems >> 20) > m.mi_elems;
        }
        return pending_dispatches >= self.limitFor(cb_has_heavy_op, prefill_early_kicked, cb_has_graph_replay);
    }
};
