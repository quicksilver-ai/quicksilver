// SPDX-License-Identifier: Apache-2.0
//! `quickcache.RecurrentStateSlot` — Per-Lane Double-Buffered Recurrent State Owner.
//!
//! Owns the committed/provisional state buffer pair for recurrent layers (such as GDN `ssm_state`)
//! during speculative decode (Epic #464 Rev 2.8 §4.2 Area 6):
//! - Per-lane `(bufs: [2]StateBuffer, current_idx: u1, pending_round: ?u64, provisional_seeded: bool)`.
//! - Pipeline depth = 1 on recurrent lanes: `beginRound(lane, round_id)` refuses with
//!   `Error.ActiveLease` while an earlier round's verdict is still pending on that lane.
//! - Bit-identical provisional start (single copy mode): because `Step.recurrent` mutates its
//!   handed state buffer in place and never chooses a buffer itself, `prepareProvisional()` ALWAYS
//!   copies `committed -> provisional` once before the round's first recurrent write (idempotent
//!   within the same round). Unseeded accept is refused with `Error.InvalidState`.
//! - Host-side only swap/discard between encodes (called in lockstep with KV rewind after the
//!   verify round's `Ledger` lease completes):
//!   - Full reject: discards provisional (`current_idx` unchanged).
//!   - Full accept: flips `current_idx ^= 1` (provisional becomes committed).
//!   - Partial accept (`0 < accepted < k`): `recomputePartialAccept()` re-copies
//!     `committed -> provisional`, invokes the caller's recompute callback over the `j` accepted
//!     tokens into `provisional`, then flips `current_idx ^= 1` and clears the round.
//! - Each lane swaps independently in batched decode.

const std = @import("std");
const qslifecycle = @import("qslifecycle");
const ledger = @import("ledger.zig");

const Allocator = std.mem.Allocator;

pub const Error = ledger.Error;
pub const Handle = qslifecycle.Handle;

/// Descriptor for one physical recurrent state buffer (committed or provisional).
/// Carries its generational buffer handle/id, optional raw GPU handle and host view, byte offset,
/// and byte length.
pub const StateBuffer = struct {
    handle: Handle = Handle.invalid,
    buffer_id: u64 = 0,
    raw: ?*anyopaque = null,
    /// Byte offset inside `raw` / backing buffer (preserved by `fromTensor`).
    byte_offset: usize = 0,
    host_bytes: ?[]u8 = null,
    nbytes: usize = 0,

    /// Convenience constructor for host-backed / unified-memory slices.
    pub fn fromHostSlice(slice: []u8, buffer_id: u64) StateBuffer {
        return .{
            .buffer_id = buffer_id,
            .host_bytes = slice,
            .nbytes = slice.len,
        };
    }

    /// Convenience constructor from any row-contiguous tensor view (`isRowContiguous`, `nbytes`,
    /// `mtlBuf`, `byteOffset`, `hostPtr`) and runtime buffer identity.
    /// Preserves `t.byteOffset()` and validates that the resulting descriptor is backed and non-empty.
    pub fn fromTensor(t: anytype, handle: Handle, buffer_id: u64) Error!StateBuffer {
        if (!t.isRowContiguous()) return Error.InvalidArgument;
        const bytes = t.nbytes();
        const sb: StateBuffer = .{
            .handle = handle,
            .buffer_id = buffer_id,
            .raw = t.mtlBuf(),
            .byte_offset = t.byteOffset(),
            .host_bytes = if (t.hostPtr()) |p| p[0..bytes] else null,
            .nbytes = bytes,
        };
        try sb.validate();
        return sb;
    }

    pub fn validate(self: StateBuffer) Error!void {
        if (self.nbytes == 0) return Error.InvalidArgument;
        // Reject unbacked all-null descriptors so every state buffer identifies real backing storage.
        if (self.raw == null and self.host_bytes == null and !self.handle.isValid() and self.buffer_id == 0) {
            return Error.InvalidArgument;
        }
        _ = std.math.add(usize, self.byte_offset, self.nbytes) catch return Error.InvalidArgument;
        if (self.host_bytes) |hb| {
            if (hb.len < self.nbytes) return Error.InvalidArgument;
        }
    }

    fn rangesOverlap(a_start: usize, a_len: usize, b_start: usize, b_len: usize) bool {
        const a_end = a_start +| a_len;
        const b_end = b_start +| b_len;
        return a_start < b_end and b_start < a_end;
    }

    pub fn aliases(a: StateBuffer, b: StateBuffer) bool {
        const off_overlap = rangesOverlap(a.byte_offset, a.nbytes, b.byte_offset, b.nbytes);
        if (a.handle.isValid() and b.handle.isValid() and Handle.eql(a.handle, b.handle) and off_overlap) return true;
        if (a.buffer_id != 0 and b.buffer_id != 0 and a.buffer_id == b.buffer_id and off_overlap) return true;
        if (a.raw != null and b.raw != null and a.raw.? == b.raw.? and off_overlap) return true;
        if (a.host_bytes) |ha| {
            if (b.host_bytes) |hb| {
                if (rangesOverlap(@intFromPtr(ha.ptr), a.nbytes, @intFromPtr(hb.ptr), b.nbytes)) return true;
            }
        }
        return false;
    }
};

/// Callback invoked by `prepareProvisional` / `recomputePartialAccept` to encode or execute
/// the bit-identical copy `committed -> provisional` before in-place recurrent writes.
pub const CopyCallback = struct {
    ctx: *anyopaque,
    copyFn: *const fn (ctx: *anyopaque, lane: usize, src_committed: StateBuffer, dst_provisional: StateBuffer) Error!void,
};

/// Callback invoked by `recomputePartialAccept` after `committed -> provisional` has been
/// restored, advancing `dst_provisional` in place through the `accepted_tokens` accepted prefix.
pub const RecomputeCallback = struct {
    ctx: *anyopaque,
    recomputeFn: *const fn (ctx: *anyopaque, lane: usize, dst_provisional: StateBuffer, accepted_tokens: usize) Error!void,
};

/// Per-lane double-buffered state record.
pub const LaneState = struct {
    bufs: [2]StateBuffer,
    current_idx: u1 = 0,
    pending_round: ?u64 = null,
    provisional_seeded: bool = false,

    pub fn committed(self: *const LaneState) StateBuffer {
        return self.bufs[self.current_idx];
    }

    pub fn provisional(self: *const LaneState) StateBuffer {
        return self.bufs[self.current_idx ^ 1];
    }

    pub fn hasPendingRound(self: *const LaneState) bool {
        return self.pending_round != null;
    }
};

/// Single lane verdict entry for atomic batched verdict application.
pub const LaneVerdict = struct {
    lane: usize,
    accepted: bool,
};

/// Host owner of per-lane `(committed, provisional)` recurrent state pairs.
/// Non-copyable owner once initialized (`deinit` releases the lane slice).
pub const RecurrentStateSlot = struct {
    allocator: Allocator,
    lanes: []LaneState = &.{},

    /// Initialize a `RecurrentStateSlot` for `lane_bufs.len` independent decode lanes.
    /// Every buffer must be backed, have `nbytes > 0`, match its pair's size, and never alias
    /// any other buffer in the slot.
    pub fn init(allocator: Allocator, lane_bufs: []const [2]StateBuffer) Error!RecurrentStateSlot {
        if (lane_bufs.len == 0) return Error.InvalidConfig;

        for (lane_bufs, 0..) |pair, i| {
            try pair[0].validate();
            try pair[1].validate();
            if (pair[0].nbytes != pair[1].nbytes) return Error.InvalidArgument;
            if (StateBuffer.aliases(pair[0], pair[1])) return Error.InvalidArgument;

            // Ensure no buffer aliases across lanes.
            for (lane_bufs[0..i]) |prev| {
                if (StateBuffer.aliases(pair[0], prev[0]) or
                    StateBuffer.aliases(pair[0], prev[1]) or
                    StateBuffer.aliases(pair[1], prev[0]) or
                    StateBuffer.aliases(pair[1], prev[1]))
                {
                    return Error.InvalidArgument;
                }
            }
        }

        const lanes = try allocator.alloc(LaneState, lane_bufs.len);
        for (lane_bufs, 0..) |pair, i| {
            lanes[i] = .{
                .bufs = pair,
                .current_idx = 0,
                .pending_round = null,
                .provisional_seeded = false,
            };
        }
        return .{
            .allocator = allocator,
            .lanes = lanes,
        };
    }

    pub fn deinit(self: *RecurrentStateSlot) void {
        if (self.lanes.len > 0) {
            self.allocator.free(self.lanes);
            self.lanes = &.{};
        }
    }

    pub fn laneCount(self: *const RecurrentStateSlot) usize {
        return self.lanes.len;
    }

    /// Open speculative round `round_id` (`>= 1`) on `lane`.
    /// Enforces pipeline depth = 1 on recurrent lanes: refuses with `Error.ActiveLease`
    /// while an earlier round's verdict is still pending on `lane`.
    pub fn beginRound(self: *RecurrentStateSlot, lane: usize, round_id: u64) Error!void {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        if (round_id == 0) return Error.InvalidArgument;
        const st = &self.lanes[lane];
        if (st.pending_round != null) return Error.ActiveLease;
        st.pending_round = round_id;
        st.provisional_seeded = false;
    }

    /// Unwind an unsubmitted round `round_id` on `lane` without flipping `current_idx`.
    pub fn abortRound(self: *RecurrentStateSlot, lane: usize, round_id: u64) Error!void {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        if (round_id == 0) return Error.InvalidArgument;
        const st = &self.lanes[lane];
        if (st.pending_round != round_id) return Error.InvalidState;
        st.pending_round = null;
        st.provisional_seeded = false;
    }

    fn copyCommittedToProvisional(lane: usize, src: StateBuffer, dst: StateBuffer, copy_cb: ?CopyCallback) Error!void {
        if (copy_cb) |cb| {
            try cb.copyFn(cb.ctx, lane, src, dst);
        } else if (src.host_bytes != null and dst.host_bytes != null) {
            @memcpy(dst.host_bytes.?[0..dst.nbytes], src.host_bytes.?[0..src.nbytes]);
        } else {
            return Error.InvalidArgument;
        }
    }

    /// Prepare and return `lane`'s provisional buffer for the active round (handed directly to
    /// `Step.recurrent`, which mutates in place and never chooses a buffer itself).
    ///
    /// Single copy mode: ALWAYS copies `committed -> provisional` once before the round's first
    /// recurrent write (idempotent on repeat calls within the same round). Uses `copy_cb` when
    /// provided; otherwise copies host slices directly when both buffers carry `host_bytes`, or
    /// refuses with `Error.InvalidArgument`.
    pub fn prepareProvisional(
        self: *RecurrentStateSlot,
        lane: usize,
        copy_cb: ?CopyCallback,
    ) Error!StateBuffer {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        const st = &self.lanes[lane];
        if (st.pending_round == null) return Error.InvalidState;

        const src = st.committed();
        const dst = st.provisional();

        if (!st.provisional_seeded) {
            try copyCommittedToProvisional(lane, src, dst, copy_cb);
            st.provisional_seeded = true;
        }
        return dst;
    }

    /// Partial-accept rewind (`0 < accepted_tokens < drafted_tokens`, Rev 2.8 §4.2 Area 6):
    /// restores `committed -> provisional`, runs `recompute_cb` over the `accepted_tokens`
    /// accepted prefix into `provisional`, and flips `current_idx ^= 1` ONLY if both copy and
    /// recompute succeed. Any failure leaves `current_idx` unchanged (committed intact) and
    /// `pending_round` open so the caller can abort or reject cleanly.
    pub fn recomputePartialAccept(
        self: *RecurrentStateSlot,
        lane: usize,
        round_id: u64,
        accepted_tokens: usize,
        copy_cb: ?CopyCallback,
        recompute_cb: RecomputeCallback,
    ) Error!void {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        if (round_id == 0 or accepted_tokens == 0) return Error.InvalidArgument;
        const st = &self.lanes[lane];
        if (st.pending_round != round_id) return Error.InvalidState;

        const src = st.committed();
        const dst = st.provisional();
        // Reset provisional_seeded before re-copying so a failed recompute cannot be mistaken
        // for a valid full-accept state.
        st.provisional_seeded = false;
        try copyCommittedToProvisional(lane, src, dst, copy_cb);
        try recompute_cb.recomputeFn(recompute_cb.ctx, lane, dst, accepted_tokens);
        st.current_idx ^= 1;
        st.pending_round = null;
        st.provisional_seeded = false;
    }

    /// Host-side only verdict application between encodes.
    /// - Validates `pending_round == round_id` (refuses none/mismatch with `Error.InvalidState`).
    /// - Refuses `accepted == true` when `!provisional_seeded` (`Error.InvalidState`), preventing
    ///   flipping `current_idx` onto an unseeded stale provisional buffer.
    /// - `accepted == true`: flips `current_idx ^= 1` (provisional becomes committed).
    /// - `accepted == false`: discards provisional (`current_idx` unchanged).
    /// Clears `pending_round` and `provisional_seeded` in both cases.
    pub fn applyVerdict(self: *RecurrentStateSlot, lane: usize, round_id: u64, accepted: bool) Error!void {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        if (round_id == 0) return Error.InvalidArgument;
        const st = &self.lanes[lane];
        if (st.pending_round != round_id) return Error.InvalidState;
        if (accepted and !st.provisional_seeded) return Error.InvalidState;
        if (accepted) {
            st.current_idx ^= 1;
        }
        st.pending_round = null;
        st.provisional_seeded = false;
    }

    /// Atomically apply per-lane verdicts for `round_id` in batched decode.
    /// Pre-validates every entry (bounds, uniqueness, matching `pending_round`, and seeded
    /// provisional state for every accepted lane) before mutating any lane so an invalid batch
    /// never leaves lanes half-swapped.
    pub fn applyBatchVerdicts(self: *RecurrentStateSlot, round_id: u64, verdicts: []const LaneVerdict) Error!void {
        if (round_id == 0) return Error.InvalidArgument;
        for (verdicts, 0..) |v, i| {
            if (v.lane >= self.lanes.len) return Error.InvalidArgument;
            for (verdicts[0..i]) |prev| {
                if (prev.lane == v.lane) return Error.InvalidArgument;
            }
            const st = &self.lanes[v.lane];
            if (st.pending_round != round_id) return Error.InvalidState;
            if (v.accepted and !st.provisional_seeded) return Error.InvalidState;
        }
        for (verdicts) |v| {
            const st = &self.lanes[v.lane];
            if (v.accepted) {
                st.current_idx ^= 1;
            }
            st.pending_round = null;
            st.provisional_seeded = false;
        }
    }

    pub fn committedBuffer(self: *const RecurrentStateSlot, lane: usize) Error!StateBuffer {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        return self.lanes[lane].committed();
    }

    /// Returns `lane`'s provisional buffer ONLY while a round is pending on `lane`.
    pub fn provisionalBuffer(self: *const RecurrentStateSlot, lane: usize) Error!StateBuffer {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        if (self.lanes[lane].pending_round == null) return Error.InvalidState;
        return self.lanes[lane].provisional();
    }

    pub fn committedIndex(self: *const RecurrentStateSlot, lane: usize) Error!u1 {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        return self.lanes[lane].current_idx;
    }

    pub fn pendingRound(self: *const RecurrentStateSlot, lane: usize) Error!?u64 {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        return self.lanes[lane].pending_round;
    }

    pub fn isProvisionalSeeded(self: *const RecurrentStateSlot, lane: usize) Error!bool {
        if (lane >= self.lanes.len) return Error.InvalidArgument;
        return self.lanes[lane].provisional_seeded;
    }

    pub fn hasAnyPendingRound(self: *const RecurrentStateSlot) bool {
        for (self.lanes) |st| {
            if (st.pending_round != null) return true;
        }
        return false;
    }
};
