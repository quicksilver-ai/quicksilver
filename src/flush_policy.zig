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

    pub const defaults: FlushPolicy = .{};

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
    /// All other fields remain untouched.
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

    /// Unified eager-CB flush predicate based on dispatch thresholds.
    pub fn shouldFlush(
        self: FlushPolicy,
        pending_dispatches: u32,
        cb_has_heavy_op: bool,
        prefill_early_kicked: bool,
        cb_has_graph_replay: bool,
    ) bool {
        return pending_dispatches >= self.limitFor(cb_has_heavy_op, prefill_early_kicked, cb_has_graph_replay);
    }
};
