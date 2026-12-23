// SPDX-License-Identifier: Apache-2.0

//! `quickcache` — Single Host Owner of Per-Sequence KV & Recurrent Cache Validity.
//!
//! Pure host package (depends only on `qslifecycle`, zero GPU or `quicksilver` core deps):
//! - `restore_point`: pure single-owner restore position policy (`StateKinds`, `RecurrentCheckpoint`,
//!   `RestorePoint`, `restorePoint`) shared across prefix attach and sequence rewind.
//! - `ledger`: authoritative host KV/recurrent validity ledger (`Ledger`) owning sequence handles,
//!   committed lengths, token histories, recurrent checkpoints, ref-counted physical pages,
//!   copy-on-write plans, and pinned execution leases.
//! - `recurrent_slot`: per-lane double-buffered recurrent state owner (`RecurrentStateSlot`) for
//!   speculative decode accept / reject / partial-accept recompute.

pub const restore_point = @import("restore_point.zig");
pub const ledger = @import("ledger.zig");
pub const recurrent_slot = @import("recurrent_slot.zig");

pub const StateKinds = restore_point.StateKinds;
pub const RecurrentCheckpoint = restore_point.RecurrentCheckpoint;
pub const RestorePoint = restore_point.RestorePoint;
pub const restorePoint = restore_point.restorePoint;

pub const Ledger = ledger.Ledger;
pub const LedgerConfig = ledger.LedgerConfig;
pub const LedgerStats = ledger.LedgerStats;
pub const SeqHandle = ledger.SeqHandle;
pub const SeqState = ledger.SeqState;
pub const PageState = ledger.PageState;
pub const LeaseId = ledger.LeaseId;
pub const LeaseToken = ledger.LeaseToken;
pub const LeaseOutcome = ledger.LeaseOutcome;
pub const LeaseView = ledger.LeaseView;
pub const LeaseSeqEntry = ledger.LeaseSeqEntry;
pub const BindItem = ledger.BindItem;
pub const BindOptions = ledger.BindOptions;
pub const BindPlan = ledger.BindPlan;
pub const CowCopy = ledger.CowCopy;
pub const RewindResult = ledger.RewindResult;
pub const EndResult = ledger.EndResult;
pub const Error = ledger.Error;

pub const RecurrentStateSlot = recurrent_slot.RecurrentStateSlot;
pub const StateBuffer = recurrent_slot.StateBuffer;
pub const CopyCallback = recurrent_slot.CopyCallback;
pub const RecomputeCallback = recurrent_slot.RecomputeCallback;
pub const LaneState = recurrent_slot.LaneState;
pub const LaneVerdict = recurrent_slot.LaneVerdict;

comptime {
    _ = restore_point;
    _ = ledger;
    _ = recurrent_slot;
}
