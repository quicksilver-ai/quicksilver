// SPDX-License-Identifier: Apache-2.0

//! `quickbatch` — Production Continuous Batching Scheduler, KV/SSM Slot Pool & Radix Prefix Cache.
//!
//! Standalone serving scheduler package with zero GPU/runtime dependencies and a pinned C ABI v3
//! (`include/quickbatch.h`) backed by `qslifecycle.Handle` / `SlotTable` and `cabi_error`:
//! - `radix_cache`: compressed-edge token-sequence radix tree with generation-tagged node handles,
//!   per-holder pin handles (preventing double-unpin and stale-node unpin), exact `evictable` vs
//!   `reclaimable` byte accounting, prompt-aware eviction credit, and deterministic LRU `trim`.
//! - `slot_pool`: strict `free -> prefilling -> decoding -> finishing -> free` slot lifecycle
//!   backed by generation-tagged `Handle`s (`SlotTable(Slot)`), ref-counted physical KV page
//!   allocator, SSM/GDN checkpoint rollback, and O(1) active-slot compaction for `B=1..64`.
//! - `scheduler`: memory admission controller (`Bill.fitsAfterEviction`), priority/background
//!   fair scheduling with anti-starvation, exclusive single-flight without head-of-line blocking,
//!   chunked prefill + decode interleaving, handle-checked commits, and zero-allocation `B=1..64`
//!   `StepPlan` formation.
//! - `c_abi`: pinned `extern struct` + `callconv(.c)` exports (`qb_last_error`, `qb_version`,
//!   `qb_radix_*`, `qb_slot_*`, `qb_scheduler_*`).

const lifecycle = @import("qslifecycle");
const quickcache = @import("quickcache");

pub const restore_point = quickcache.restore_point;
pub const radix_cache = @import("radix_cache.zig");
pub const slot_pool = @import("slot_pool.zig");
pub const scheduler = @import("scheduler.zig");
pub const c_abi = @import("c_abi.zig");

// Ensure C ABI compile-time layout assertions and exports are always included when importing `quickbatch`.
comptime {
    _ = c_abi;
}

// Shared generational handle & pure restore-point policy exports.
pub const Handle = lifecycle.Handle;
pub const StateKinds = restore_point.StateKinds;
pub const RecurrentCheckpoint = restore_point.RecurrentCheckpoint;
pub const RestorePoint = restore_point.RestorePoint;
pub const restorePoint = restore_point.restorePoint;

// Radix prefix cache exports.
pub const RadixPrefixCache = radix_cache.RadixPrefixCache;
pub const PrefixMatch = radix_cache.PrefixMatch;
pub const InsertResult = radix_cache.InsertResult;
pub const TrimResult = radix_cache.TrimResult;
pub const RadixStats = radix_cache.RadixStats;
pub const PeekResult = radix_cache.PeekResult;

// Slot pool & KV/SSM page manager exports.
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
