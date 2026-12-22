//! `quicksilver.kv` — Single-owner KV validity layer.
//!
//! `Ledger` (`ledger.zig`) is the authoritative host owner of every fact that makes
//! KV-cache memory valid: sequence handles (slot + non-wrapping generation), committed
//! sequence lengths and token histories, reference-counted physical pages, copy-on-write
//! plans, and pinned execution leases.

pub const ledger = @import("ledger.zig");
pub const recurrent_slot = @import("recurrent_slot.zig");

pub const Ledger = ledger.Ledger;
pub const RecurrentStateSlot = recurrent_slot.RecurrentStateSlot;
pub const StateBuffer = recurrent_slot.StateBuffer;
pub const CopyCallback = recurrent_slot.CopyCallback;
pub const RecomputeCallback = recurrent_slot.RecomputeCallback;
pub const LaneState = recurrent_slot.LaneState;
pub const LaneVerdict = recurrent_slot.LaneVerdict;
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

comptime {
    _ = recurrent_slot;
}
