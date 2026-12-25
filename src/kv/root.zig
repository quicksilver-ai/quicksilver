// SPDX-License-Identifier: Apache-2.0

//! `quicksilver.kv` — Compatibility re-export of `packages/quickcache` (`quickcache`).
//!
//! All pure-host KV & recurrent cache ownership (`Ledger`, `RecurrentStateSlot`, `restorePoint`)
//! lives in standalone `packages/quickcache`.

const quickcache = @import("quickcache");
pub const pool = @import("pool.zig");
pub const kernels = @import("kernels.zig");

pub const restore_point = quickcache.restore_point;
pub const ledger = quickcache.ledger;
pub const recurrent_slot = quickcache.recurrent_slot;

pub const KvPool = pool.KvPool;
pub const KvPoolConfig = pool.KvPoolConfig;
pub const KvLease = pool.KvLease;
pub const CaptureShape = pool.CaptureShape;
pub const RopeAppendConfig = pool.RopeAppendConfig;
pub const PagedAttentionConfig = pool.PagedAttentionConfig;

pub const StateKinds = quickcache.StateKinds;
pub const RecurrentCheckpoint = quickcache.RecurrentCheckpoint;
pub const RestorePoint = quickcache.RestorePoint;
pub const restorePoint = quickcache.restorePoint;

pub const Ledger = quickcache.Ledger;
pub const RecurrentStateSlot = quickcache.RecurrentStateSlot;
pub const StateBuffer = quickcache.StateBuffer;
pub const CopyCallback = quickcache.CopyCallback;
pub const RecomputeCallback = quickcache.RecomputeCallback;
pub const LaneState = quickcache.LaneState;
pub const LaneVerdict = quickcache.LaneVerdict;
pub const LedgerConfig = quickcache.LedgerConfig;
pub const LedgerStats = quickcache.LedgerStats;
pub const SeqHandle = quickcache.SeqHandle;
pub const SeqState = quickcache.SeqState;
pub const PageState = quickcache.PageState;
pub const LeaseId = quickcache.LeaseId;
pub const LeaseToken = quickcache.LeaseToken;
pub const LeaseOutcome = quickcache.LeaseOutcome;
pub const LeaseView = quickcache.LeaseView;
pub const LeaseSeqEntry = quickcache.LeaseSeqEntry;
pub const BindItem = quickcache.BindItem;
pub const BindOptions = quickcache.BindOptions;
pub const BindPlan = quickcache.BindPlan;
pub const CowCopy = quickcache.CowCopy;
pub const RewindResult = quickcache.RewindResult;
pub const EndResult = quickcache.EndResult;
pub const Error = quickcache.Error;

comptime {
    _ = quickcache;
}
