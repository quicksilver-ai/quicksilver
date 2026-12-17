//! `quicksilver.kv` — Single-owner KV validity layer.
//!
//! `Ledger` (`ledger.zig`) is the authoritative host owner of every fact that makes
//! KV-cache memory valid: sequence handles (slot + non-wrapping generation), committed
//! sequence lengths and token histories, reference-counted physical pages, copy-on-write
//! plans, and pinned execution leases.
//!
//! `KvPool` (`pool.zig`) borrows `*Ledger`, binds it to one GPU queue, owns layer K/V
//! buffers, and mediates all KV dispatches through `qs.llm.Step` leases. Raw KV kernels
//! stay strictly private (`!@hasDecl(qs.kv, "kernels")`).

pub const ledger = @import("ledger.zig");
const pool_mod = @import("pool.zig");

pub const Ledger = ledger.Ledger;
pub const LedgerConfig = ledger.LedgerConfig;
pub const LedgerStats = ledger.LedgerStats;
pub const SeqHandle = ledger.SeqHandle;
pub const SeqState = ledger.SeqState;
pub const PageState = ledger.PageState;
pub const LeaseId = ledger.LeaseId;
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

pub const KvPool = pool_mod.KvPool;
pub const KvPoolConfig = pool_mod.KvPoolConfig;
pub const KvLease = pool_mod.KvLease;
pub const KvError = pool_mod.KvError;
pub const RopeConfig = pool_mod.RopeConfig;
pub const PagedAttnConfig = pool_mod.PagedAttnConfig;
