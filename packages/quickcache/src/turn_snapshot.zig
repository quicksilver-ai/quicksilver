// SPDX-License-Identifier: Apache-2.0

//! `quickcache.TurnSnapshot` — Reuse of the last conversation in an engine with recurrent state.
//!
//! The KV cache of a finished turn stays in its engine slot. Recurrent state cannot go back, so the
//! engine copies it once per turn, at `capturePoint`, into one device buffer that it owns. This type
//! owns the rest: which slot is kept, for which tokens, and whether the copy may be used.
//!
//! The order of calls for one turn:
//! 1. `take`: a hit gives the kept slot and the restore point. The engine copies the state back.
//!    After a miss the engine takes another slot; if it must take the kept one, it calls `evict`.
//! 2. `beginCapture`, then the engine copies the state, then `finishCapture`.
//! 3. `release`: says whether the slot stays as it is or must be reset.
//!
//! There is one device buffer, so `beginCapture` ends the life of the previous snapshot. Anything
//! that goes wrong ends in "no snapshot". All calls come from the thread that owns the slots.
//!
//! It makes its own handle numbers, and `Ledger.takeReleasedStates` does not know them. So an engine uses either this
//! type or a `Ledger` with recurrent checkpoints, not both.

const std = @import("std");
const ledger = @import("ledger.zig");
const restore_point = @import("restore_point.zig");

const Allocator = std.mem.Allocator;

pub const Error = ledger.Error;

pub const TurnSnapshot = struct {
    allocator: Allocator,
    state: State = .empty,
    slot: u32 = 0,
    key: u64 = 0,
    checkpoint: restore_point.RecurrentCheckpoint = .{ .token_pos = 0, .state_handle = 0 },
    /// The tokens before `checkpoint.token_pos`.
    tokens: std.ArrayList(u32) = .empty,
    last_handle: u64 = 0,

    pub const State = enum {
        empty,
        /// The device copy is not finished.
        capturing,
        /// Finished. The request that made the copy, or that took it, still runs in `slot`.
        in_use,
        /// The slot is idle and can be taken.
        kept,
    };

    pub const Hit = struct {
        slot: u32,
        point: restore_point.RestorePoint,
    };

    pub fn init(allocator: Allocator) TurnSnapshot {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *TurnSnapshot) void {
        self.tokens.deinit(self.allocator);
        self.* = undefined;
    }

    /// The number of prompt tokens after which the engine copies its state. `history_len` is the part
    /// that the next turn repeats, or 0 if that is unknown. Then only the last token is left out,
    /// because a restored request must still run one token to get logits. 0 means: copy nothing.
    pub fn capturePoint(prompt_len: u32, history_len: u32) u32 {
        if (history_len > 0 and history_len < prompt_len) return history_len;
        return restore_point.maxRestoreTokens(prompt_len);
    }

    /// Gives the kept slot to a request that continues its conversation. Null if the prompt does not
    /// start with the kept tokens, or has none after them.
    pub fn take(self: *TurnSnapshot, prompt: []const u32, key: u64) ?Hit {
        if (self.state != .kept or key != self.key) return null;
        const kept = self.tokens.items;
        if (prompt.len <= kept.len or !std.mem.eql(u32, prompt[0..kept.len], kept)) return null;
        const point = restore_point.restorePoint(.hybrid, self.checkpoint.token_pos, &.{self.checkpoint});
        if (point.token_pos == 0) return null;
        self.state = .in_use;
        return .{ .slot = self.slot, .point = point };
    }

    /// The idle slot that a new conversation should take last.
    pub fn keptSlot(self: *const TurnSnapshot) ?u32 {
        return if (self.state == .kept) self.slot else null;
    }

    /// Starts the copy of the state of `slot` after `prefix`. Returns the handle of the copy. The
    /// previous snapshot is gone, also if this fails.
    pub fn beginCapture(self: *TurnSnapshot, slot: u32, key: u64, prefix: []const u32) Error!u64 {
        self.invalidate();
        const len = std.math.cast(u32, prefix.len) orelse return Error.SequenceTooLong;
        if (len == 0) return Error.InvalidArgument;
        // Exact size: the engine counts these bytes in its memory budget.
        self.tokens.ensureTotalCapacityPrecise(self.allocator, len) catch return Error.OutOfMemory;
        self.tokens.appendSliceAssumeCapacity(prefix);
        self.last_handle += 1;
        self.slot = slot;
        self.key = key;
        self.checkpoint = .{ .token_pos = len, .state_handle = self.last_handle };
        self.state = .capturing;
        return self.last_handle;
    }

    /// The device copy `handle` is complete.
    pub fn finishCapture(self: *TurnSnapshot, handle: u64) Error!void {
        if (self.state != .capturing) return Error.InvalidState;
        if (handle != self.checkpoint.state_handle) return Error.StaleHandle;
        self.state = .in_use;
    }

    /// The request in `slot` has ended. True: leave the slot as it is, its conversation can continue.
    /// False: the slot holds nothing of value, reset it. `keep` is false after an error or a cancel.
    pub fn release(self: *TurnSnapshot, slot: u32, keep: bool) bool {
        if (self.state == .empty or self.slot != slot) return false;
        if (!keep or self.state != .in_use) {
            self.invalidate();
            return false;
        }
        self.state = .kept;
        return true;
    }

    /// `slot` gets another conversation.
    pub fn evict(self: *TurnSnapshot, slot: u32) void {
        if (self.state != .empty and self.slot == slot) self.invalidate();
    }

    /// Forgets the snapshot. The slot of a kept one must then be reset before its next use.
    pub fn invalidate(self: *TurnSnapshot) void {
        self.state = .empty;
        self.checkpoint = .{ .token_pos = 0, .state_handle = 0 };
        self.tokens.clearRetainingCapacity();
    }

    pub fn hostBytes(self: *const TurnSnapshot) usize {
        return self.tokens.capacity * @sizeOf(u32);
    }

    /// `invalidate`, and frees the host memory. Returns the number of bytes.
    pub fn trim(self: *TurnSnapshot) usize {
        const freed = self.hostBytes();
        self.invalidate();
        self.tokens.clearAndFree(self.allocator);
        return freed;
    }
};
