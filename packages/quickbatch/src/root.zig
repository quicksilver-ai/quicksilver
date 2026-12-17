//! `quickbatch` — Production Continuous Batching Scheduler, KV/SSM Slot Pool & Radix Prefix Cache
//! backed by a single shared `quicksilver.kv.Ledger` (`QB_ABI_VERSION` 2).
//!
//! Pure host serving scheduler package with zero GPU calls and a pinned C ABI
//! (`include/quickbatch.h`) so any language or inference engine can link to it:
//! - `kv`: re-exported `quicksilver.kv` single-owner `Ledger`, `SeqHandle`, `LeaseId`, `BindItem`,
//!   `BindPlan`, `LeaseView`, `CowCopy`, `LeaseOutcome`, `LedgerConfig`, `LedgerStats`.
//! - `radix_cache`: compressed-edge token-sequence radix tree holding ledger `radix_refs`,
//!   ref-counted pinning, exact `evictable` vs `reclaimable` byte accounting, prompt-aware
//!   eviction credit, and LRU `trim` returning bytes only (no raw page IDs).
//! - `slot_pool`: strict `free -> prefilling -> decoding -> finishing -> free` slot lifecycle
//!   using 64-bit `SeqHandle`s, delegating slot/page ownership to `*Ledger`, SSM/GDN checkpoint
//!   rollback, and O(1) active-slot compaction for `B=1..64` batched forwards.
//! - `scheduler`: memory admission controller (`Bill.fitsAfterEviction`), priority/background
//!   fair scheduling with anti-starvation, exclusive single-flight without head-of-line blocking,
//!   chunked prefill + decode interleaving, `Ledger.planBind` pre-eviction, and zero-allocation
//!   `B=1..64` `StepPlan` formation.
//! - `c_abi`: pinned `extern struct` + `callconv(.c)` exports (`qb_version`, `qb_ledger_*`,
//!   `qb_lease_*`, `qb_radix_*`, `qb_slot_*`, `qb_scheduler_*`).

pub const kv = @import("quicksilver").kv;
pub const radix_cache = @import("radix_cache.zig");
pub const slot_pool = @import("slot_pool.zig");
pub const scheduler = @import("scheduler.zig");
pub const c_abi = @import("c_abi.zig");

// Shared Ledger exports.
pub const Ledger = kv.Ledger;
pub const LedgerConfig = kv.LedgerConfig;
pub const LedgerStats = kv.LedgerStats;
pub const SeqHandle = kv.SeqHandle;
pub const SeqState = kv.SeqState;
pub const PageState = kv.PageState;
pub const LeaseId = kv.LeaseId;
pub const LeaseOutcome = kv.LeaseOutcome;
pub const BindItem = kv.BindItem;
pub const BindOptions = kv.BindOptions;
pub const BindPlan = kv.BindPlan;
pub const CowCopy = kv.CowCopy;
pub const LeaseView = kv.LeaseView;

// Radix prefix cache exports.
pub const RadixPrefixCache = radix_cache.RadixPrefixCache;
pub const PrefixMatch = radix_cache.PrefixMatch;
pub const InsertResult = radix_cache.InsertResult;
pub const TrimResult = radix_cache.TrimResult;
pub const RadixStats = radix_cache.RadixStats;
pub const PeekResult = radix_cache.PeekResult;

// Slot pool & SSM checkpoint exports.
pub const SlotPool = slot_pool.SlotPool;
pub const SlotPoolConfig = slot_pool.SlotPoolConfig;
pub const Slot = slot_pool.Slot;
pub const SlotPhase = slot_pool.SlotPhase;
pub const SlotInfo = slot_pool.SlotInfo;
pub const SlotPoolStats = slot_pool.SlotPoolStats;
pub const SsmCheckpoint = slot_pool.SsmCheckpoint;
pub const RollbackResult = slot_pool.RollbackResult;

// Continuous batching & prefill-interleave scheduler exports.
pub const Scheduler = scheduler.Scheduler;
pub const BatchScheduler = scheduler.Scheduler;
pub const SchedulerConfig = scheduler.SchedulerConfig;
pub const Bill = scheduler.Bill;
pub const AdmissionVerdict = scheduler.AdmissionVerdict;
pub const Priority = scheduler.Priority;
pub const StepKind = scheduler.StepKind;
pub const StepItem = scheduler.StepItem;
pub const StepPlan = scheduler.StepPlan;
pub const SubmitRequest = scheduler.SubmitRequest;
pub const SchedulerStats = scheduler.SchedulerStats;
pub const MAX_BATCH_SIZE = scheduler.MAX_BATCH_SIZE;
