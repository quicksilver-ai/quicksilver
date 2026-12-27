// SPDX-License-Identifier: Apache-2.0

//! `quickbatch` — Production Continuous Batching Scheduler & Slot Pool.
//!
//! Standalone serving scheduler package with zero GPU/runtime dependencies and a pinned C ABI v5
//! (`include/quickbatch.h`) backed by `qslifecycle` (`Handle` / `SlotTable`), `quickcache`
//! (`Ledger` / `RadixPrefixCache` / `restorePoint` / `StateKinds`), and `cabi_error`:
//! - `slot_pool`: strict `free -> prefilling -> decoding -> finishing -> free` slot lifecycle
//!   backed by generation-tagged `Handle`s (`SlotTable(Slot)`), ref-counted physical KV page
//!   allocator, SSM/GDN checkpoint rollback, and O(1) active-slot compaction for `B=1..64`.
//! - `scheduler`: memory admission controller (`Bill.fitsAfterEviction`), priority/background
//!   fair scheduling with anti-starvation, exclusive single-flight without head-of-line blocking,
//!   chunked prefill + decode interleaving, handle-checked commits, and zero-allocation `B=1..64`
//!   `StepPlan` formation.
//! - `c_abi`: pinned `extern struct` + `callconv(.c)` exports (`qb_last_error`, `qb_version`,
//!   `qb_ledger_*`, `qb_radix_*`, `qb_slot_*`, `qb_scheduler_*`).

const lifecycle = @import("qslifecycle");

pub const slot_pool = @import("slot_pool.zig");
pub const scheduler = @import("scheduler.zig");
pub const c_abi = @import("c_abi.zig");

// Ensure C ABI compile-time layout assertions and exports are always included when importing `quickbatch`.
comptime {
    _ = c_abi;
}

// Shared generational handle type.
pub const Handle = lifecycle.Handle;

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
pub const MEMORY_BUDGET_NOT_SET = scheduler.MEMORY_BUDGET_NOT_SET;
pub const postWeightMemoryBudget = scheduler.postWeightMemoryBudget;
pub const Bill = scheduler.Bill;
pub const AdmissionVerdict = scheduler.AdmissionVerdict;
pub const Priority = scheduler.Priority;
pub const StepKind = scheduler.StepKind;
pub const StepItem = scheduler.StepItem;
pub const StepPlan = scheduler.StepPlan;
pub const SubmitRequest = scheduler.SubmitRequest;
pub const SchedulerStats = scheduler.SchedulerStats;
pub const MAX_BATCH_SIZE = scheduler.MAX_BATCH_SIZE;
