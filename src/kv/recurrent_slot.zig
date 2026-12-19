// SPDX-License-Identifier: Apache-2.0
//! `quicksilver.kv.RecurrentStateSlot` — Per-Lane Double-Buffered Recurrent State Owner.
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
const types = @import("../types.zig");
const lifecycle_handle = @import("../lifecycle/handle.zig");
const ledger = @import("ledger.zig");

const Allocator = std.mem.Allocator;

pub const Error = ledger.Error;
pub const Handle = lifecycle_handle.Handle;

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

    /// Convenience constructor from a row-contiguous `Tensor` view and runtime buffer identity.
    /// Preserves `t.byte_offset` and validates that the resulting descriptor is backed and non-empty.
    pub fn fromTensor(t: types.Tensor, handle: Handle, buffer_id: u64) Error!StateBuffer {
        if (!t.isRowContiguous()) return Error.InvalidArgument;
        const bytes = t.nbytes();
        const sb: StateBuffer = .{
            .handle = handle,
            .buffer_id = buffer_id,
            .raw = t.mtl_buf,
            .byte_offset = t.byte_offset,
            .host_bytes = if (t.host_ptr) |p| p[0..bytes] else null,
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

// ── Unit Tests ───────────────────────────────────────────────────────────────

/// Deterministic in-place recurrent state step (models a nonlinear GDN `ssm_state` update).
/// Mutates `state` in place, depending on both prior `state` bytes and input token `tok`.
fn applyInPlaceRecurrentStep(state: []u8, tok: u32) void {
    var carry: u32 = tok *% 0x9E37_79B1 +% 0x85EB_CA6B;
    for (state, 0..) |*b, idx| {
        const cur: u32 = b.*;
        const mixed = ((cur *% 33) ^ carry ^ @as(u32, @intCast(idx * 17))) +% (tok & 0xFF);
        b.* = @truncate(mixed ^ (mixed >> 8));
        carry = (carry *% 1664525) +% 1013904223 ^ @as(u32, b.*);
    }
}

test "RecurrentStateSlot: enforces non-aliasing, backing storage, and matching sizes" {
    const a = std.testing.allocator;
    var b0: [32]u8 = @splat(0x11);
    var b1: [32]u8 = @splat(0x22);
    var b_small: [16]u8 = @splat(0x33);

    try std.testing.expectError(Error.InvalidConfig, RecurrentStateSlot.init(a, &.{}));

    try std.testing.expectError(
        Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 1),
            StateBuffer.fromHostSlice(&b_small, 2),
        }}),
    );

    try std.testing.expectError(
        Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{ .{ .nbytes = 0 }, .{ .nbytes = 0 } }}),
    );

    try std.testing.expectError(
        Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 1),
            StateBuffer.fromHostSlice(&b0, 2),
        }}),
    );
    try std.testing.expectError(
        Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 7),
            StateBuffer.fromHostSlice(&b1, 7),
        }}),
    );

    var b2: [32]u8 = @splat(0x44);
    try std.testing.expectError(
        Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{
            .{ StateBuffer.fromHostSlice(&b0, 1), StateBuffer.fromHostSlice(&b1, 2) },
            .{ StateBuffer.fromHostSlice(&b2, 3), StateBuffer.fromHostSlice(&b1, 4) },
        }),
    );

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&b0, 1), StateBuffer.fromHostSlice(&b1, 2) },
    });
    defer slot.deinit();
    try std.testing.expectEqual(@as(usize, 1), slot.laneCount());
}

test "RecurrentStateSlot: reject restores committed state bit-for-bit" {
    const a = std.testing.allocator;
    var b0: [64]u8 = undefined;
    var b1: [64]u8 = @splat(0xEE);
    for (&b0, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    const initial_snapshot = b0;

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&b0, 10), StateBuffer.fromHostSlice(&b1, 11) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 1);
    const prov = try slot.prepareProvisional(0, null);
    try std.testing.expectEqualSlices(u8, &initial_snapshot, prov.host_bytes.?);

    applyInPlaceRecurrentStep(prov.host_bytes.?, 999);
    try std.testing.expect(!std.mem.eql(u8, &initial_snapshot, prov.host_bytes.?));

    try slot.applyVerdict(0, 1, false);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, null), try slot.pendingRound(0));
    try std.testing.expect(!(try slot.isProvisionalSeeded(0)));
    try std.testing.expectEqualSlices(u8, &initial_snapshot, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: partial accept recomputes j accepted tokens from committed into provisional and matches plain decode bit-for-bit" {
    const a = std.testing.allocator;
    var ref_state: [64]u8 = undefined;
    for (&ref_state, 0..) |*byte, i| byte.* = @truncate((i * 19 + 11) ^ 0x5A);

    var buf_a: [64]u8 = ref_state;
    var buf_b: [64]u8 = @splat(0xCC);

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&buf_a, 200), StateBuffer.fromHostSlice(&buf_b, 201) },
    });
    defer slot.deinit();

    const drafted = [_]u32{ 101, 202, 303, 404 };
    const accepted_count: usize = 2;

    // Plain reference advances ONLY through the 2 accepted tokens.
    for (drafted[0..accepted_count]) |tok| {
        applyInPlaceRecurrentStep(&ref_state, tok);
    }

    // Speculative draft advances provisional through ALL 4 drafted tokens (diverging on tokens 3 & 4).
    try slot.beginRound(0, 7);
    const prov = try slot.prepareProvisional(0, null);
    for (drafted) |tok| {
        applyInPlaceRecurrentStep(prov.host_bytes.?, tok);
    }
    try std.testing.expect(!std.mem.eql(u8, &ref_state, prov.host_bytes.?));

    const RecomputeCtx = struct {
        tokens: []const u32,
        fail: bool = false,
        fn run(ctx: *anyopaque, _: usize, dst: StateBuffer, n_acc: usize) Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail) return Error.InvalidState;
            for (self.tokens[0..n_acc]) |tok| {
                applyInPlaceRecurrentStep(dst.host_bytes.?, tok);
            }
        }
    };

    // Failure during recompute leaves committed intact, round pending, and provisional_seeded cleared.
    var fail_ctx: RecomputeCtx = .{ .tokens = &drafted, .fail = true };
    try std.testing.expectError(
        Error.InvalidState,
        slot.recomputePartialAccept(0, 7, accepted_count, null, .{
            .ctx = @ptrCast(&fail_ctx),
            .recomputeFn = RecomputeCtx.run,
        }),
    );
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, 7), try slot.pendingRound(0));
    try std.testing.expect(!(try slot.isProvisionalSeeded(0)));
    // Unseeded full-accept is now refused after failed recompute.
    try std.testing.expectError(Error.InvalidState, slot.applyVerdict(0, 7, true));

    // Succeeding partial-accept recomputes 2 accepted tokens from committed into provisional and flips.
    var ok_ctx: RecomputeCtx = .{ .tokens = &drafted, .fail = false };
    try slot.recomputePartialAccept(0, 7, accepted_count, null, .{
        .ctx = @ptrCast(&ok_ctx),
        .recomputeFn = RecomputeCtx.run,
    });
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, null), try slot.pendingRound(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: reject then accept across four rounds matches plain decode bit-for-bit" {
    const a = std.testing.allocator;
    var ref_state: [64]u8 = undefined;
    for (&ref_state, 0..) |*byte, i| byte.* = @truncate((i * 13 + 5) ^ 0xA5);

    var buf_a: [64]u8 = ref_state;
    var buf_b: [64]u8 = @splat(0xDE);

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&buf_a, 100), StateBuffer.fromHostSlice(&buf_b, 101) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 1);
    const prov1_a = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStep(prov1_a.host_bytes.?, 42);
    const prov1_b = try slot.prepareProvisional(0, null);
    try std.testing.expectEqual(prov1_a.buffer_id, prov1_b.buffer_id);
    applyInPlaceRecurrentStep(prov1_b.host_bytes.?, 77);
    try slot.applyVerdict(0, 1, false);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    applyInPlaceRecurrentStep(&ref_state, 314);
    try slot.beginRound(0, 2);
    const prov2 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStep(prov2.host_bytes.?, 314);
    try slot.applyVerdict(0, 2, true);
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    try slot.beginRound(0, 3);
    const prov3 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStep(prov3.host_bytes.?, 8888);
    try slot.applyVerdict(0, 3, false);
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    applyInPlaceRecurrentStep(&ref_state, 271);
    try slot.beginRound(0, 4);
    const prov4 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStep(prov4.host_bytes.?, 271);
    try slot.applyVerdict(0, 4, true);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: per-lane independence in batch of 2 and depth=1 ActiveLease guard" {
    const a = std.testing.allocator;
    var l0_a: [32]u8 = @splat(0x10);
    var l0_b: [32]u8 = @splat(0xAA);
    var l1_a: [32]u8 = @splat(0x20);
    var l1_b: [32]u8 = @splat(0xBB);

    var expected_l0: [32]u8 = l0_a;
    applyInPlaceRecurrentStep(&expected_l0, 55);
    const expected_l1: [32]u8 = l1_a;

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&l0_a, 1), StateBuffer.fromHostSlice(&l0_b, 2) },
        .{ StateBuffer.fromHostSlice(&l1_a, 3), StateBuffer.fromHostSlice(&l1_b, 4) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 10);
    try std.testing.expectError(Error.ActiveLease, slot.beginRound(0, 11));
    try slot.beginRound(1, 10);
    const p0 = try slot.prepareProvisional(0, null);
    const p1 = try slot.prepareProvisional(1, null);
    applyInPlaceRecurrentStep(p0.host_bytes.?, 55);
    applyInPlaceRecurrentStep(p1.host_bytes.?, 66);

    try std.testing.expectError(Error.InvalidArgument, slot.applyBatchVerdicts(10, &.{
        .{ .lane = 0, .accepted = true },
        .{ .lane = 0, .accepted = false },
    }));
    try slot.applyBatchVerdicts(10, &.{
        .{ .lane = 0, .accepted = true },
        .{ .lane = 1, .accepted = false },
    });

    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(1));
    try std.testing.expectEqualSlices(u8, &expected_l0, (try slot.committedBuffer(0)).host_bytes.?);
    try std.testing.expectEqualSlices(u8, &expected_l1, (try slot.committedBuffer(1)).host_bytes.?);
}

test "RecurrentStateSlot: single copy callback idempotency, unbacked/offset guards, and unseeded accept refusal" {
    const a = std.testing.allocator;
    const unbacked: StateBuffer = .{ .nbytes = 64 };
    try std.testing.expectError(Error.InvalidArgument, unbacked.validate());

    var slab: [128]u8 = @splat(0x7A);
    const raw_buf: *anyopaque = @ptrFromInt(0x9000);
    const t_c = try types.Tensor.initContiguous(raw_buf, 0, slab[0..64].ptr, &.{16}, .float32);
    const t_p_ok = try types.Tensor.initContiguous(raw_buf, 64, slab[64..128].ptr, &.{16}, .float32);
    const t_p_bad = try types.Tensor.initContiguous(raw_buf, 32, slab[32..96].ptr, &.{16}, .float32);

    const sb_c = try StateBuffer.fromTensor(t_c, .{ .slot = 1, .generation = 1 }, 500);
    const sb_p_ok = try StateBuffer.fromTensor(t_p_ok, .{ .slot = 1, .generation = 1 }, 500);
    const sb_p_bad = try StateBuffer.fromTensor(t_p_bad, .{ .slot = 1, .generation = 1 }, 500);
    try std.testing.expect(!StateBuffer.aliases(sb_c, sb_p_ok));
    try std.testing.expect(StateBuffer.aliases(sb_c, sb_p_bad));
    try std.testing.expectError(Error.InvalidArgument, RecurrentStateSlot.init(a, &.{.{ sb_c, sb_p_bad }}));

    var slot = try RecurrentStateSlot.init(a, &.{.{ sb_c, sb_p_ok }});
    defer slot.deinit();
    try slot.beginRound(0, 1);
    try std.testing.expectError(Error.InvalidState, slot.applyVerdict(0, 1, true));
    try slot.abortRound(0, 1);
    try std.testing.expect(!slot.hasAnyPendingRound());
}
