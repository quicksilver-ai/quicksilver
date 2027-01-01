// SPDX-License-Identifier: Apache-2.0

//! `quickcache` — Single Host Owner of Per-Sequence KV & Recurrent Cache Validity.
//!
//! Pure host package (depends only on `qslifecycle`, zero GPU or `quicksilver` core deps):
//! - `restore_point`: pure single-owner restore position policy (`StateKinds`, `RecurrentCheckpoint`,
//!   `RestorePoint`, `restorePoint`) shared across prefix attach and sequence rewind.
//! - `radix_cache`: compressed-edge token-sequence radix prefix cache (`RadixPrefixCache`) with
//!   generation-tagged node handles, per-holder pin handles, exact `evictable`/`reclaimable` byte
//!   accounting, deterministic LRU eviction, and `restorePoint`-clamped prefix matching.
//! - `ledger`: authoritative host KV/recurrent validity ledger (`Ledger`) owning sequence handles,
//!   committed lengths, token histories, recurrent checkpoints, ref-counted physical pages,
//!   copy-on-write plans, and pinned execution leases.
//! - `state_handles`: one table that counts who still keeps a copy of recurrent state (`StateHandles`).
//! - `recurrent_slot`: per-lane double-buffered recurrent state owner (`RecurrentStateSlot`) for
//!   speculative decode accept / reject / partial-accept recompute.
//! - `turn_snapshot`: owner of the one kept conversation of an engine with recurrent state
//!   (`TurnSnapshot`), so that its next turn skips the tokens it repeats.

pub const restore_point = @import("restore_point.zig");
pub const radix_cache = @import("radix_cache.zig");
pub const ledger = @import("ledger.zig");
pub const state_handles = @import("state_handles.zig");
pub const recurrent_slot = @import("recurrent_slot.zig");
pub const turn_snapshot = @import("turn_snapshot.zig");

pub const StateKinds = restore_point.StateKinds;
pub const RecurrentCheckpoint = restore_point.RecurrentCheckpoint;
pub const RestorePoint = restore_point.RestorePoint;
pub const restorePoint = restore_point.restorePoint;
pub const maxRestoreTokens = restore_point.maxRestoreTokens;

pub const RadixPrefixCache = radix_cache.RadixPrefixCache;
pub const PrefixMatch = radix_cache.PrefixMatch;
pub const InsertResult = radix_cache.InsertResult;
pub const TrimResult = radix_cache.TrimResult;
pub const RadixStats = radix_cache.RadixStats;
pub const PeekResult = radix_cache.PeekResult;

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

pub const StateHandles = state_handles.StateHandles;

pub const RecurrentStateSlot = recurrent_slot.RecurrentStateSlot;
pub const StateBuffer = recurrent_slot.StateBuffer;
pub const CopyCallback = recurrent_slot.CopyCallback;
pub const RecomputeCallback = recurrent_slot.RecomputeCallback;
pub const LaneState = recurrent_slot.LaneState;
pub const LaneVerdict = recurrent_slot.LaneVerdict;

pub const TurnSnapshot = turn_snapshot.TurnSnapshot;

comptime {
    _ = restore_point;
    _ = radix_cache;
    _ = ledger;
    _ = state_handles;
    _ = recurrent_slot;
    _ = turn_snapshot;
}
