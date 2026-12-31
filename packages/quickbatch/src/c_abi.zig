// SPDX-License-Identifier: Apache-2.0

//! Pinned C ABI v7 for `quickbatch` (`libquickbatch` / any FFI consumer: C, C++, Rust, Swift, Python, Go).
//!
//! Exports:
//! - `qb_last_error`, `qb_version`, `qb_version_string`
//! - `qb_ledger_*`    (shared single-owner KV page ledger handle passed to `qb_slot_pool_create_with_ledger` / `qb_scheduler_create_with_ledger`)
//! - `qb_radix_*`     (compressed-edge radix prefix cache with generation-tagged node & pin handles)
//! - `qb_slot_*`      (KV/SSM slot pool & page manager with generation-tagged slot handles)
//! - `qb_scheduler_*` (continuous batching, admission control & handle-checked B=1..64 step planner)
//!
//! Every exported C symbol routes through `cabi_error.Slot` so failing calls always leave a
//! non-empty thread-local diagnostic readable via `qb_last_error()`, and successful calls clear it.
//! All structs crossing the boundary are `extern struct` with explicit fixed-width fields,
//! zero implicit padding, and compile-time pinned `@sizeOf`/`@offsetOf` invariants matching
//! `include/quickbatch.h`.

const std = @import("std");
const cabi_error = @import("cabi_error");
const lifecycle = @import("qslifecycle");
const quickcache = @import("quickcache");
const restore_point = quickcache.restore_point;
const radix_mod = quickcache.radix_cache;
const slot_mod = @import("slot_pool.zig");
const sched_mod = @import("scheduler.zig");

const Ledger = quickcache.Ledger;
const Handle = lifecycle.Handle;
const StateKinds = restore_point.StateKinds;
const RadixPrefixCache = radix_mod.RadixPrefixCache;
const SlotPool = slot_mod.SlotPool;
const SlotPhase = slot_mod.SlotPhase;
const Scheduler = sched_mod.Scheduler;

const QuickbatchErrorTag = struct {};
const Err = cabi_error.Slot(QuickbatchErrorTag, 1024);

// ── ABI Version, Constants & Status Codes ────────────────────────────────────

pub const QB_ABI_VERSION: u32 = 7;
pub const QB_VERSION_MAJOR: u32 = 0;
pub const QB_VERSION_MINOR: u32 = 5;
pub const QB_VERSION_PATCH: u32 = 0;
pub const QB_VERSION_STRING: [:0]const u8 = "0.5.0";

pub const QB_STATE_ATTENTION_ONLY: u32 = @backingInt(StateKinds.attention_only);
pub const QB_STATE_HYBRID: u32 = @backingInt(StateKinds.hybrid);

pub const QB_HANDLE_INVALID: u64 = Handle.invalid.toU64();
pub const QB_MEMORY_BUDGET_NOT_SET: u64 = sched_mod.MEMORY_BUDGET_NOT_SET;

pub const QB_OK: c_int = 0;
pub const QB_ERR_INVALID_ARG: c_int = -1;
pub const QB_ERR_OUT_OF_MEMORY: c_int = -2;
pub const QB_ERR_NOT_FOUND: c_int = -3;
pub const QB_ERR_INVALID_STATE: c_int = -4;
pub const QB_ERR_CAPACITY_FULL: c_int = -5;
pub const QB_ERR_REFUSED_MEMORY: c_int = -6;
pub const QB_ERR_STALE_HANDLE: c_int = -7;
pub const QB_ERR_DUPLICATE_ID: c_int = -8;

pub const exported_symbols: []const []const u8 = &.{
    "qb_last_error",
    "qb_version",
    "qb_version_string",
    "qb_ledger_create",
    "qb_ledger_destroy",
    "qb_ledger_take_released_states",
    "qb_radix_create",
    "qb_radix_destroy",
    "qb_radix_insert",
    "qb_radix_match",
    "qb_radix_pin_match",
    "qb_radix_pin_chain",
    "qb_radix_unpin_chain",
    "qb_radix_trim",
    "qb_radix_reclaimable_for",
    "qb_radix_stats",
    "qb_slot_pool_create",
    "qb_slot_pool_create_with_ledger",
    "qb_slot_pool_destroy",
    "qb_slot_acquire",
    "qb_slot_transition",
    "qb_slot_advance_prefill",
    "qb_slot_append_tokens",
    "qb_slot_rollback",
    "qb_slot_rewind_speculative",
    "qb_slot_release",
    "qb_slot_info",
    "qb_slot_active_handles",
    "qb_slot_decoding_handles",
    "qb_slot_pool_stats",
    "qb_scheduler_config_default",
    "qb_scheduler_config_apply_post_weight_budget",
    "qb_scheduler_create",
    "qb_scheduler_create_with_ledger",
    "qb_scheduler_destroy",
    "qb_scheduler_check_admission",
    "qb_scheduler_submit",
    "qb_scheduler_plan_step",
    "qb_scheduler_commit_prefill",
    "qb_scheduler_commit_decode",
    "qb_scheduler_rollback",
    "qb_scheduler_record_step",
    "qb_scheduler_set_ready_places",
    "qb_scheduler_cancel",
    "qb_scheduler_evict_cache",
    "qb_scheduler_take_released_states",
    "qb_scheduler_stats",
};

pub const infallible_symbols: []const []const u8 = &.{
    "qb_version",
    "qb_version_string",
    "qb_radix_destroy",
    "qb_slot_pool_destroy",
    "qb_scheduler_config_default",
    "qb_scheduler_config_apply_post_weight_budget",
    "qb_scheduler_destroy",
};

// ── Opaque C Handles ─────────────────────────────────────────────────────────

pub const QbLedger = opaque {};
pub const QbRadixCache = opaque {};
pub const QbSlotPool = opaque {};
pub const QbScheduler = opaque {};

// ── Pinned `extern struct` Types ─────────────────────────────────────────────

pub const QbVersion = extern struct {
    abi_version: u32 = QB_ABI_VERSION,
    major: u32 = QB_VERSION_MAJOR,
    minor: u32 = QB_VERSION_MINOR,
    patch: u32 = QB_VERSION_PATCH,
};

pub const QbSubmitRequest = extern struct {
    request_id: u64 = 0,
    prompt_tokens: ?[*]const i32 = null,
    prompt_len: u32 = 0,
    max_new_tokens: u32 = 0,
    priority: u8 = @backingInt(sched_mod.Priority.normal),
    flags: u8 = 0,
    _pad0: [6]u8 = .{ 0, 0, 0, 0, 0, 0 },
    transient_extra_bytes: u64 = 0,
};

pub const QbBill = sched_mod.Bill;
pub const QbPrefixMatch = radix_mod.PrefixMatch;
pub const QbInsertResult = radix_mod.InsertResult;
pub const QbTrimResult = radix_mod.TrimResult;
pub const QbRadixStats = radix_mod.RadixStats;
pub const QbRollbackResult = slot_mod.RollbackResult;
pub const QbSlotInfo = slot_mod.SlotInfo;
pub const QbSlotPoolStats = slot_mod.SlotPoolStats;
pub const QbSchedulerConfig = sched_mod.SchedulerConfig;
pub const QbStepItem = sched_mod.StepItem;
pub const QbStepPlan = sched_mod.StepPlan;
pub const QbSchedulerStats = sched_mod.SchedulerStats;

// ── Compile-Time Pinned Layout Assertions (matches `include/quickbatch.h`) ───

comptime {
    if (QB_HANDLE_INVALID != 0x0000_0000_FFFF_FFFF) @compileError("QB_HANDLE_INVALID mismatch");

    if (@sizeOf(QbVersion) != 16) @compileError("QbVersion ABI size mismatch");
    if (@offsetOf(QbVersion, "patch") != 12) @compileError("QbVersion.patch offset mismatch");

    if (@sizeOf(QbBill) != 40) @compileError("QbBill ABI size mismatch");
    if (@offsetOf(QbBill, "reclaimable") != 24) @compileError("QbBill.reclaimable offset mismatch");
    if (@offsetOf(QbBill, "chunk") != 32) @compileError("QbBill.chunk offset mismatch");

    if (@sizeOf(QbPrefixMatch) != 32) @compileError("QbPrefixMatch ABI size mismatch");
    if (@offsetOf(QbPrefixMatch, "leaf_node") != 0) @compileError("QbPrefixMatch.leaf_node offset mismatch");
    if (@offsetOf(QbPrefixMatch, "ssm_checkpoint_id") != 8) @compileError("QbPrefixMatch.ssm_checkpoint_id offset mismatch");
    if (@offsetOf(QbPrefixMatch, "matched_tokens") != 16) @compileError("QbPrefixMatch.matched_tokens offset mismatch");
    if (@offsetOf(QbPrefixMatch, "exact_node_boundary") != 28) @compileError("QbPrefixMatch.exact_node_boundary offset mismatch");

    if (@sizeOf(QbInsertResult) != 32) @compileError("QbInsertResult ABI size mismatch");
    if (@offsetOf(QbInsertResult, "leaf_node") != 0) @compileError("QbInsertResult.leaf_node offset mismatch");
    if (@offsetOf(QbInsertResult, "inserted_bytes") != 8) @compileError("QbInsertResult.inserted_bytes offset mismatch");
    if (@offsetOf(QbInsertResult, "inserted_pages") != 16) @compileError("QbInsertResult.inserted_pages offset mismatch");

    if (@sizeOf(QbTrimResult) != 16) @compileError("QbTrimResult ABI size mismatch");
    if (@offsetOf(QbTrimResult, "evicted_nodes") != 12) @compileError("QbTrimResult.evicted_nodes offset mismatch");

    if (@sizeOf(QbRadixStats) != 48) @compileError("QbRadixStats ABI size mismatch");
    if (@offsetOf(QbRadixStats, "page_size") != 40) @compileError("QbRadixStats.page_size offset mismatch");

    if (@sizeOf(QbRollbackResult) != 24) @compileError("QbRollbackResult ABI size mismatch");
    if (@offsetOf(QbRollbackResult, "restored_ssm_handle") != 16) @compileError("QbRollbackResult.restored_ssm_handle offset mismatch");

    if (@sizeOf(QbSlotInfo) != 56) @compileError("QbSlotInfo ABI size mismatch");
    if (@offsetOf(QbSlotInfo, "slot_handle") != 0) @compileError("QbSlotInfo.slot_handle offset mismatch");
    if (@offsetOf(QbSlotInfo, "request_id") != 8) @compileError("QbSlotInfo.request_id offset mismatch");
    if (@offsetOf(QbSlotInfo, "kv_page_count") != 44) @compileError("QbSlotInfo.kv_page_count offset mismatch");
    if (@offsetOf(QbSlotInfo, "phase") != 48) @compileError("QbSlotInfo.phase offset mismatch");

    if (@sizeOf(QbSlotPoolStats) != 32) @compileError("QbSlotPoolStats ABI size mismatch");
    if (@offsetOf(QbSlotPoolStats, "page_size") != 24) @compileError("QbSlotPoolStats.page_size offset mismatch");

    if (@sizeOf(QbSchedulerConfig) != 80) @compileError("QbSchedulerConfig ABI size mismatch");
    if (@offsetOf(QbSchedulerConfig, "bytes_per_page") != 40) @compileError("QbSchedulerConfig.bytes_per_page offset mismatch");
    if (@offsetOf(QbSchedulerConfig, "radix_max_bytes") != 56) @compileError("QbSchedulerConfig.radix_max_bytes offset mismatch");
    if (@offsetOf(QbSchedulerConfig, "state_kinds") != 64) @compileError("QbSchedulerConfig.state_kinds offset mismatch");
    if (@offsetOf(QbSchedulerConfig, "abi_version") != 68) @compileError("QbSchedulerConfig.abi_version offset mismatch");
    if (@offsetOf(QbSchedulerConfig, "interleave_max_pause_ms") != 76) @compileError("QbSchedulerConfig.interleave_max_pause_ms offset mismatch");

    if (@sizeOf(QbStepItem) != 48) @compileError("QbStepItem ABI size mismatch");
    if (@offsetOf(QbStepItem, "slot_handle") != 8) @compileError("QbStepItem.slot_handle offset mismatch");
    if (@offsetOf(QbStepItem, "token_offset") != 20) @compileError("QbStepItem.token_offset offset mismatch");
    if (@offsetOf(QbStepItem, "ssm_checkpoint_handle") != 40) @compileError("QbStepItem.ssm_checkpoint_handle offset mismatch");

    if (@offsetOf(QbStepPlan, "item_count") != 8) @compileError("QbStepPlan.item_count offset mismatch");
    if (@offsetOf(QbStepPlan, "evicted_bytes") != 24) @compileError("QbStepPlan.evicted_bytes offset mismatch");
    if (@offsetOf(QbStepPlan, "items") != 32) @compileError("QbStepPlan.items offset mismatch");

    if (@sizeOf(QbSchedulerStats) != 64) @compileError("QbSchedulerStats ABI size mismatch");
    if (@offsetOf(QbSchedulerStats, "available_memory_bytes") != 56) @compileError("QbSchedulerStats.available_memory_bytes offset mismatch");

    if (@sizeOf(usize) == 8) {
        if (@sizeOf(QbStepPlan) != 40) @compileError("QbStepPlan ABI size mismatch");
        if (@sizeOf(QbSubmitRequest) != 40) @compileError("QbSubmitRequest ABI size mismatch");
        if (@offsetOf(QbSubmitRequest, "transient_extra_bytes") != 32) @compileError("QbSubmitRequest.transient_extra_bytes offset mismatch");
    }
}

// ── Unified Error Set & Translation Helpers ──────────────────────────────────

const ApiError = error{
    InvalidArg,
    OutOfMemory,
    NotFound,
    InvalidState,
    CapacityFull,
    RefusedMemory,
    StaleHandle,
    DuplicateId,
};

fn mapApiErr(err: ApiError) c_int {
    return switch (err) {
        error.InvalidArg => QB_ERR_INVALID_ARG,
        error.OutOfMemory => QB_ERR_OUT_OF_MEMORY,
        error.NotFound => QB_ERR_NOT_FOUND,
        error.InvalidState => QB_ERR_INVALID_STATE,
        error.CapacityFull => QB_ERR_CAPACITY_FULL,
        error.RefusedMemory => QB_ERR_REFUSED_MEMORY,
        error.StaleHandle => QB_ERR_STALE_HANDLE,
        error.DuplicateId => QB_ERR_DUPLICATE_ID,
    };
}

fn fromRadixErr(err: radix_mod.Error) ApiError {
    return switch (err) {
        error.InvalidConfig => error.InvalidArg,
        error.StaleHandle => error.StaleHandle,
        error.StateHandleUnsupported => refuseStateHandle("prefix cache"),
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn refuseStateHandle(comptime owner: []const u8) ApiError {
    Err.setFmt("a " ++ owner ++ " on its own takes no state handle, because it could not give it back; pass 0, or use a scheduler or a shared ledger", .{});
    return error.InvalidArg;
}

fn fromSlotErr(err: slot_mod.Error) ApiError {
    return switch (err) {
        error.InvalidConfig, error.InvalidPage, error.InvalidRollback => error.InvalidArg,
        error.StaleHandle => error.StaleHandle,
        error.InvalidTransition, error.DoubleFree, error.WrongThread, error.ActiveLease => error.InvalidState,
        error.PoolExhausted, error.OutOfKvPages => error.CapacityFull,
        error.DuplicateStateHandle => error.DuplicateId,
        error.StateHandleUnsupported => refuseStateHandle("slot pool"),
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn fromSchedErr(err: sched_mod.Error) ApiError {
    return switch (err) {
        error.InvalidConfig, error.InvalidRequest => error.InvalidArg,
        error.DuplicateRequestId, error.DuplicateStateHandle => error.DuplicateId,
        error.RequestNotFound => error.NotFound,
        error.StaleHandle => error.StaleHandle,
        error.InvalidPhase, error.WrongThread, error.ActiveLease => error.InvalidState,
        error.RefusedMemory => error.RefusedMemory,
        error.OutOfKvPages => error.CapacityFull,
        error.LedgerHasScheduler => {
            Err.setFmt("another scheduler uses this ledger; destroy it first, or use another ledger", .{});
            return error.InvalidState;
        },
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn fromLedgerErr(err: quickcache.Error) ApiError {
    return switch (err) {
        error.InvalidConfig, error.InvalidArgument, error.InvalidRewind, error.SequenceTooLong, error.TokenMismatch, error.InvalidPage => error.InvalidArg,
        error.StaleHandle => error.StaleHandle,
        error.DuplicateSequence, error.DuplicateStateHandle => error.DuplicateId,
        error.InvalidState, error.ActiveLease, error.InvalidLease, error.WrongQueue, error.WrongThread => error.InvalidState,
        error.PoolExhausted, error.OutOfPages => error.CapacityFull,
        error.OutOfMemory => error.OutOfMemory,
    };
}

const LedgerBox = struct {
    ledger: Ledger,
    borrowers: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
};

const SlotPoolBox = struct {
    pool: SlotPool,
    borrowed_ledger: ?*LedgerBox = null,
};

const SchedulerBox = struct {
    sched: Scheduler,
    borrowed_ledger: ?*LedgerBox = null,
};

pub fn unwrapLedgerForTest(raw: *QbLedger) *Ledger {
    if (comptime !@import("builtin").is_test) @compileError("unwrapLedgerForTest is test-only");
    const box: *LedgerBox = @ptrCast(@alignCast(raw));
    return &box.ledger;
}

pub fn unwrapSlotPoolForTest(raw: *QbSlotPool) *SlotPool {
    if (comptime !@import("builtin").is_test) @compileError("unwrapSlotPoolForTest is test-only");
    const box: *SlotPoolBox = @ptrCast(@alignCast(raw));
    return &box.pool;
}

fn asLedgerBox(raw: ?*QbLedger) ApiError!*LedgerBox {
    const p = raw orelse return error.InvalidArg;
    return @ptrCast(@alignCast(p));
}

fn asRadix(raw: ?*QbRadixCache) ApiError!*RadixPrefixCache {
    const p = raw orelse return error.InvalidArg;
    return @ptrCast(@alignCast(p));
}

fn asRadixConst(raw: ?*const QbRadixCache) ApiError!*const RadixPrefixCache {
    const p = raw orelse return error.InvalidArg;
    return @ptrCast(@alignCast(p));
}

fn asSlotPoolBox(raw: ?*QbSlotPool) ApiError!*SlotPoolBox {
    const p = raw orelse return error.InvalidArg;
    return @ptrCast(@alignCast(p));
}

fn asSlotPool(raw: ?*QbSlotPool) ApiError!*SlotPool {
    return &(try asSlotPoolBox(raw)).pool;
}

fn asSlotPoolConst(raw: ?*const QbSlotPool) ApiError!*const SlotPool {
    const p = raw orelse return error.InvalidArg;
    const box: *const SlotPoolBox = @ptrCast(@alignCast(p));
    return &box.pool;
}

fn asSchedulerBox(raw: ?*QbScheduler) ApiError!*SchedulerBox {
    const p = raw orelse return error.InvalidArg;
    return @ptrCast(@alignCast(p));
}

fn asScheduler(raw: ?*QbScheduler) ApiError!*Scheduler {
    return &(try asSchedulerBox(raw)).sched;
}

fn asSchedulerConst(raw: ?*const QbScheduler) ApiError!*const Scheduler {
    const p = raw orelse return error.InvalidArg;
    const box: *const SchedulerBox = @ptrCast(@alignCast(p));
    return &box.sched;
}

fn decodePriority(raw: u8) ApiError!sched_mod.Priority {
    return switch (raw) {
        0 => .background,
        1 => .normal,
        2 => .high,
        else => error.InvalidArg,
    };
}

fn decodeSlotPhase(raw: u8) ApiError!SlotPhase {
    return switch (raw) {
        0 => .free,
        1 => .prefilling,
        2 => .decoding,
        3 => .finishing,
        else => error.InvalidArg,
    };
}

fn decodeStepKind(raw: u8) ApiError!sched_mod.StepKind {
    return switch (raw) {
        0 => .idle,
        1 => .prefill_chunk,
        2 => .decode_batch,
        else => error.InvalidArg,
    };
}

// ── Internal Implementations ─────────────────────────────────────────────────

fn versionImpl(out_ver: ?*QbVersion) u32 {
    if (out_ver) |v| v.* = .{};
    return QB_ABI_VERSION;
}

fn versionStringImpl() [*:0]const u8 {
    return QB_VERSION_STRING.ptr;
}

fn ledgerCreateImpl(
    max_slots: u16,
    num_pages: u32,
    page_size: u32,
    bytes_per_page: u64,
    raw_state_kinds: u32,
) ApiError!*QbLedger {
    const state_kinds = StateKinds.fromRaw(raw_state_kinds) orelse {
        Err.setFmt(
            "qb_ledger_create: invalid state_kinds ({d}); must declare QB_STATE_ATTENTION_ONLY ({d}) or QB_STATE_HYBRID ({d})",
            .{ raw_state_kinds, QB_STATE_ATTENTION_ONLY, QB_STATE_HYBRID },
        );
        return error.InvalidArg;
    };
    const box = std.heap.c_allocator.create(LedgerBox) catch return error.OutOfMemory;
    box.* = .{
        .ledger = Ledger.init(std.heap.c_allocator, .{
            .max_slots = max_slots,
            .num_pages = num_pages,
            .page_size = page_size,
            .bytes_per_page = bytes_per_page,
            .state_kinds = state_kinds,
            .enforce_owner_thread = true,
        }) catch |err| {
            std.heap.c_allocator.destroy(box);
            return fromLedgerErr(err);
        },
    };
    return @ptrCast(box);
}

fn ledgerDestroyImpl(handle: ?*QbLedger) ApiError!c_int {
    const raw = handle orelse return QB_OK;
    const box: *LedgerBox = @ptrCast(@alignCast(raw));
    box.ledger.checkOwnerThread() catch {
        Err.setFmt("qb_ledger_destroy: must be called on the ledger's creator thread", .{});
        return error.InvalidState;
    };
    const live_borrowers = box.borrowers.load(.acquire);
    if (live_borrowers > 0) {
        Err.setFmt(
            "qb_ledger_destroy: cannot destroy ledger while {d} borrower(s) are still live; destroy all borrowing slot pools and schedulers first",
            .{live_borrowers},
        );
        return error.InvalidState;
    }
    const active_leases = box.ledger.activeLeaseCount();
    if (active_leases > 0) {
        Err.setFmt(
            "qb_ledger_destroy: cannot destroy ledger while {d} lease(s) are still active",
            .{active_leases},
        );
        return error.InvalidState;
    }
    box.ledger.deinit();
    std.heap.c_allocator.destroy(box);
    return QB_OK;
}

fn ledgerTakeReleasedStatesImpl(handle: ?*QbLedger, out_handles: ?[*]u64, max_handles: u32) ApiError!u32 {
    const box = try asLedgerBox(handle);
    const out = out_handles orelse return error.InvalidArg;
    const n = box.ledger.takeReleasedStates(out[0..max_handles]) catch |err| return fromLedgerErr(err);
    return @intCast(n);
}

fn schedulerTakeReleasedStatesImpl(handle: ?*QbScheduler, out_handles: ?[*]u64, max_handles: u32) ApiError!u32 {
    const sched = try asScheduler(handle);
    const out = out_handles orelse return error.InvalidArg;
    const n = sched.takeReleasedStates(out[0..max_handles]) catch |err| return fromSchedErr(err);
    return @intCast(n);
}

fn radixCreateImpl(page_size: u32, bytes_per_page: u64, max_bytes: u64, raw_state_kinds: u32) ApiError!*QbRadixCache {
    const state_kinds = StateKinds.fromRaw(raw_state_kinds) orelse {
        Err.setFmt(
            "qb_radix_create: invalid state_kinds ({d}); must declare QB_STATE_ATTENTION_ONLY ({d}) or QB_STATE_HYBRID ({d})",
            .{ raw_state_kinds, QB_STATE_ATTENTION_ONLY, QB_STATE_HYBRID },
        );
        return error.InvalidArg;
    };
    const ptr = std.heap.c_allocator.create(RadixPrefixCache) catch return error.OutOfMemory;
    ptr.* = RadixPrefixCache.initWithConfig(std.heap.c_allocator, page_size, bytes_per_page, max_bytes, state_kinds) catch |err| {
        std.heap.c_allocator.destroy(ptr);
        return fromRadixErr(err);
    };
    return @ptrCast(ptr);
}

fn radixDestroyImpl(handle: ?*QbRadixCache) void {
    const cache = asRadix(handle) catch return;
    cache.deinit();
    std.heap.c_allocator.destroy(cache);
}

fn radixInsertImpl(
    handle: ?*QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
    page_ids: ?[*]const u32,
    num_pages: u32,
    ssm_checkpoint_id: u64,
    out_result: ?*QbInsertResult,
) ApiError!c_int {
    const cache = try asRadix(handle);
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return error.InvalidArg)[0..num_tokens];
    const page_slice: []const u32 = if (num_pages == 0) &.{} else (page_ids orelse return error.InvalidArg)[0..num_pages];
    const res = cache.insertPrefixWithSsm(tok_slice, page_slice, ssm_checkpoint_id) catch |err| return fromRadixErr(err);
    if (out_result) |o| o.* = res;
    return QB_OK;
}

fn radixMatchImpl(
    handle: ?*QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
    out_pages: ?[*]u32,
    max_pages: u32,
    out_match: ?*QbPrefixMatch,
) ApiError!c_int {
    const cache = try asRadix(handle);
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return error.InvalidArg)[0..num_tokens];
    const page_slice: []u32 = if (max_pages == 0) &.{} else (out_pages orelse return error.InvalidArg)[0..max_pages];
    const m = cache.matchPrefix(tok_slice, page_slice);
    if (out_match) |o| o.* = m;
    return QB_OK;
}

fn radixPinMatchImpl(
    handle: ?*QbRadixCache,
    match_ptr: ?*const QbPrefixMatch,
    out_pin_handle: ?*u64,
) ApiError!c_int {
    const cache = try asRadix(handle);
    const m = match_ptr orelse return error.InvalidArg;
    const out = out_pin_handle orelse return error.InvalidArg;
    const pin = cache.pinMatch(m.*) catch |err| return fromRadixErr(err);
    out.* = pin.toU64();
    return QB_OK;
}

fn radixPinChainImpl(handle: ?*QbRadixCache, leaf_node: u64, out_pin_handle: ?*u64) ApiError!c_int {
    const cache = try asRadix(handle);
    const out = out_pin_handle orelse return error.InvalidArg;
    const pin = cache.pinChain(Handle.fromU64(leaf_node)) catch |err| return fromRadixErr(err);
    out.* = pin.toU64();
    return QB_OK;
}

fn radixUnpinChainImpl(handle: ?*QbRadixCache, pin_handle: u64) ApiError!c_int {
    const cache = try asRadix(handle);
    cache.unpinChain(Handle.fromU64(pin_handle)) catch |err| return fromRadixErr(err);
    return QB_OK;
}

fn radixTrimImpl(
    handle: ?*QbRadixCache,
    want_bytes: u64,
    out_trim: ?*QbTrimResult,
) ApiError!c_int {
    const cache = try asRadix(handle);
    const res: QbTrimResult = cache.trimSummary(want_bytes);
    if (out_trim) |o| o.* = res;
    return QB_OK;
}

fn radixReclaimableForImpl(
    handle: ?*const QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
) ApiError!u64 {
    const cache = try asRadixConst(handle);
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return error.InvalidArg)[0..num_tokens];
    return cache.reclaimableBytesFor(tok_slice);
}

fn radixStatsImpl(handle: ?*const QbRadixCache, out_stats: ?*QbRadixStats) ApiError!c_int {
    const cache = try asRadixConst(handle);
    const out = out_stats orelse return error.InvalidArg;
    out.* = cache.stats();
    return QB_OK;
}

fn slotPoolCreateImpl(
    max_slots: u16,
    total_pages: u32,
    page_size: u32,
    bytes_per_page: u64,
    raw_state_kinds: u32,
) ApiError!*QbSlotPool {
    const state_kinds = StateKinds.fromRaw(raw_state_kinds) orelse {
        Err.setFmt(
            "qb_slot_pool_create: invalid state_kinds ({d}); must declare QB_STATE_ATTENTION_ONLY ({d}) or QB_STATE_HYBRID ({d})",
            .{ raw_state_kinds, QB_STATE_ATTENTION_ONLY, QB_STATE_HYBRID },
        );
        return error.InvalidArg;
    };
    const box = std.heap.c_allocator.create(SlotPoolBox) catch return error.OutOfMemory;
    box.* = .{
        .pool = SlotPool.init(std.heap.c_allocator, .{
            .max_slots = max_slots,
            .total_pages = total_pages,
            .page_size = page_size,
            .bytes_per_page = bytes_per_page,
            .state_kinds = state_kinds,
        }) catch |err| {
            std.heap.c_allocator.destroy(box);
            return fromSlotErr(err);
        },
        .borrowed_ledger = null,
    };
    return @ptrCast(box);
}

fn slotPoolCreateWithLedgerImpl(
    ledger_ptr: ?*QbLedger,
    max_slots: u16,
) ApiError!*QbSlotPool {
    const ledger_box = try asLedgerBox(ledger_ptr);
    const lcfg = ledger_box.ledger.config();
    const box = std.heap.c_allocator.create(SlotPoolBox) catch return error.OutOfMemory;
    box.* = .{
        .pool = SlotPool.initWithLedger(std.heap.c_allocator, .{
            .max_slots = max_slots,
            .total_pages = lcfg.num_pages,
            .page_size = lcfg.page_size,
            .bytes_per_page = lcfg.bytes_per_page,
            .state_kinds = lcfg.state_kinds,
        }, &ledger_box.ledger) catch |err| {
            std.heap.c_allocator.destroy(box);
            return fromSlotErr(err);
        },
        .borrowed_ledger = ledger_box,
    };
    _ = ledger_box.borrowers.fetchAdd(1, .acq_rel);
    return @ptrCast(box);
}

fn slotPoolDestroyImpl(handle: ?*QbSlotPool) void {
    const box = asSlotPoolBox(handle) catch return;
    box.pool.deinit();
    if (box.borrowed_ledger) |lb| {
        const prev = lb.borrowers.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }
    std.heap.c_allocator.destroy(box);
}

fn slotAcquireImpl(
    handle: ?*QbSlotPool,
    request_id: u64,
    prompt_tokens: ?[*]const i32,
    prompt_len: u32,
    max_new_tokens: u32,
    priority: u8,
    flags: u8,
    out_slot_handle: ?*u64,
) ApiError!c_int {
    const pool = try asSlotPool(handle);
    const out = out_slot_handle orelse return error.InvalidArg;
    if (prompt_len == 0) return error.InvalidArg;
    const toks = (prompt_tokens orelse return error.InvalidArg)[0..prompt_len];
    const sh = pool.acquire(request_id, toks, max_new_tokens, priority, flags) catch |err| return fromSlotErr(err);
    out.* = sh.toU64();
    return QB_OK;
}

fn slotTransitionImpl(handle: ?*QbSlotPool, slot_handle: u64, new_phase: u8) ApiError!c_int {
    const pool = try asSlotPool(handle);
    const phase = try decodeSlotPhase(new_phase);
    pool.transition(Handle.fromU64(slot_handle), phase) catch |err| return fromSlotErr(err);
    return QB_OK;
}

fn slotAdvancePrefillImpl(
    handle: ?*QbSlotPool,
    slot_handle: u64,
    tokens_processed: u32,
    ssm_handle: u64,
) ApiError!c_int {
    const pool = try asSlotPool(handle);
    pool.advancePrefill(Handle.fromU64(slot_handle), tokens_processed, ssm_handle) catch |err| return fromSlotErr(err);
    return QB_OK;
}

fn slotAppendTokensImpl(
    handle: ?*QbSlotPool,
    slot_handle: u64,
    tokens: ?[*]const i32,
    num_tokens: u32,
    ssm_handle: u64,
) ApiError!c_int {
    const pool = try asSlotPool(handle);
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return error.InvalidArg)[0..num_tokens];
    pool.appendDecodedTokens(Handle.fromU64(slot_handle), tok_slice, ssm_handle) catch |err| return fromSlotErr(err);
    return QB_OK;
}

fn slotRollbackImpl(
    handle: ?*QbSlotPool,
    slot_handle: u64,
    target_kv_len: u32,
    out_rollback: ?*QbRollbackResult,
) ApiError!c_int {
    const pool = try asSlotPool(handle);
    const res = pool.rollbackTo(Handle.fromU64(slot_handle), target_kv_len) catch |err| return fromSlotErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

fn slotRewindSpeculativeImpl(
    handle: ?*QbSlotPool,
    slot_handle: u64,
    rejected_tokens: u32,
    out_rollback: ?*QbRollbackResult,
) ApiError!c_int {
    const pool = try asSlotPool(handle);
    const res = pool.rewindSpeculative(Handle.fromU64(slot_handle), rejected_tokens) catch |err| return fromSlotErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

fn slotReleaseImpl(handle: ?*QbSlotPool, slot_handle: u64) ApiError!c_int {
    const pool = try asSlotPool(handle);
    pool.releaseImmediate(Handle.fromU64(slot_handle)) catch |err| return fromSlotErr(err);
    return QB_OK;
}

fn slotInfoImpl(handle: ?*const QbSlotPool, slot_handle: u64, out_info: ?*QbSlotInfo) ApiError!c_int {
    const pool = try asSlotPoolConst(handle);
    const out = out_info orelse return error.InvalidArg;
    out.* = pool.slotInfo(Handle.fromU64(slot_handle)) catch |err| return fromSlotErr(err);
    return QB_OK;
}

fn slotActiveHandlesImpl(handle: ?*const QbSlotPool, out_handles: ?[*]u64, max_handles: u32) ApiError!u32 {
    const pool = try asSlotPoolConst(handle);
    if (out_handles == null and max_handles > 0) return error.InvalidArg;
    const src = pool.activeSlots();
    if (out_handles) |dst| {
        const n = @min(src.len, max_handles);
        for (0..n) |i| dst[i] = src[i].toU64();
    }
    return @intCast(src.len);
}

fn slotDecodingHandlesImpl(handle: ?*const QbSlotPool, out_handles: ?[*]u64, max_handles: u32) ApiError!u32 {
    const pool = try asSlotPoolConst(handle);
    if (out_handles == null and max_handles > 0) return error.InvalidArg;
    const src = pool.decodingSlots();
    if (out_handles) |dst| {
        const n = @min(src.len, max_handles);
        for (0..n) |i| dst[i] = src[i].toU64();
    }
    return @intCast(src.len);
}

fn slotPoolStatsImpl(handle: ?*const QbSlotPool, out_stats: ?*QbSlotPoolStats) ApiError!c_int {
    const pool = try asSlotPoolConst(handle);
    const out = out_stats orelse return error.InvalidArg;
    out.* = pool.stats();
    return QB_OK;
}

fn schedulerConfigDefaultImpl(out_cfg: ?*QbSchedulerConfig) void {
    const out = out_cfg orelse return;
    out.* = .{
        .bytes_per_page = 0,
        .state_kinds = .unset,
        .abi_version = QB_ABI_VERSION,
    };
}

fn schedulerConfigApplyPostWeightBudgetImpl(
    cfg_ptr: ?*QbSchedulerConfig,
    total_budget_bytes: u64,
    weight_bytes: u64,
    fixed_scratch_bytes: u64,
) void {
    const cfg = cfg_ptr orelse return;
    cfg.* = cfg.withPostWeightBudget(total_budget_bytes, weight_bytes, fixed_scratch_bytes);
}

fn schedulerCreateImpl(cfg_ptr: ?*const QbSchedulerConfig) ApiError!*QbScheduler {
    const p = cfg_ptr orelse return error.InvalidArg;
    if (p.abi_version != QB_ABI_VERSION) { // before the copy: the struct of an old caller can be shorter
        Err.setFmt(
            "qb_scheduler_create: ABI version mismatch (got {d}, expected QB_ABI_VERSION={d}; rebuild caller against quickbatch.h v{d})",
            .{ p.abi_version, QB_ABI_VERSION, QB_ABI_VERSION },
        );
        return error.InvalidArg;
    }
    const cfg: QbSchedulerConfig = p.*;
    if (!cfg.state_kinds.isValid()) {
        Err.setFmt(
            "qb_scheduler_create: invalid state_kinds ({d}); must declare QB_STATE_ATTENTION_ONLY ({d}) or QB_STATE_HYBRID ({d})",
            .{ @backingInt(cfg.state_kinds), QB_STATE_ATTENTION_ONLY, QB_STATE_HYBRID },
        );
        return error.InvalidArg;
    }
    const box = std.heap.c_allocator.create(SchedulerBox) catch return error.OutOfMemory;
    box.* = .{
        .sched = Scheduler.init(std.heap.c_allocator, cfg) catch |err| {
            std.heap.c_allocator.destroy(box);
            return fromSchedErr(err);
        },
        .borrowed_ledger = null,
    };
    return @ptrCast(box);
}

fn schedulerCreateWithLedgerImpl(
    cfg_ptr: ?*const QbSchedulerConfig,
    ledger_ptr: ?*QbLedger,
) ApiError!*QbScheduler {
    const p = cfg_ptr orelse return error.InvalidArg;
    const ledger_box = try asLedgerBox(ledger_ptr);
    if (p.abi_version != QB_ABI_VERSION) { // before the copy: the struct of an old caller can be shorter
        Err.setFmt(
            "qb_scheduler_create_with_ledger: ABI version mismatch (got {d}, expected QB_ABI_VERSION={d}; rebuild caller against quickbatch.h v{d})",
            .{ p.abi_version, QB_ABI_VERSION, QB_ABI_VERSION },
        );
        return error.InvalidArg;
    }
    const cfg: QbSchedulerConfig = p.*;
    if (!cfg.state_kinds.isValid()) {
        Err.setFmt(
            "qb_scheduler_create_with_ledger: invalid state_kinds ({d}); must declare QB_STATE_ATTENTION_ONLY ({d}) or QB_STATE_HYBRID ({d})",
            .{ @backingInt(cfg.state_kinds), QB_STATE_ATTENTION_ONLY, QB_STATE_HYBRID },
        );
        return error.InvalidArg;
    }
    const box = std.heap.c_allocator.create(SchedulerBox) catch return error.OutOfMemory;
    box.* = .{
        .sched = Scheduler.initWithLedger(std.heap.c_allocator, cfg, &ledger_box.ledger) catch |err| {
            std.heap.c_allocator.destroy(box);
            return fromSchedErr(err);
        },
        .borrowed_ledger = ledger_box,
    };
    _ = ledger_box.borrowers.fetchAdd(1, .acq_rel);
    return @ptrCast(box);
}

fn schedulerDestroyImpl(handle: ?*QbScheduler) void {
    const box = asSchedulerBox(handle) catch return;
    box.sched.deinit();
    if (box.borrowed_ledger) |lb| {
        const prev = lb.borrowers.fetchSub(1, .acq_rel);
        std.debug.assert(prev > 0);
    }
    std.heap.c_allocator.destroy(box);
}

fn schedulerCheckAdmissionImpl(
    handle: ?*const QbScheduler,
    prompt_tokens: ?[*]const i32,
    prompt_len: u32,
    max_new_tokens: u32,
    flags: u8,
    transient_extra_bytes: u64,
    out_bill: ?*QbBill,
) ApiError!c_int {
    const sched = try asSchedulerConst(handle);
    if (prompt_len == 0) return error.InvalidArg;
    const toks = (prompt_tokens orelse return error.InvalidArg)[0..prompt_len];
    const skip_cache = (flags & sched_mod.SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
    const verdict = sched.checkAdmission(toks, max_new_tokens, skip_cache, transient_extra_bytes, out_bill);
    return @backingInt(verdict);
}

fn schedulerSubmitImpl(handle: ?*QbScheduler, req_ptr: ?*const QbSubmitRequest) ApiError!c_int {
    const sched = try asScheduler(handle);
    const r = req_ptr orelse return error.InvalidArg;
    if (r.prompt_len == 0) return error.InvalidArg;
    const toks = (r.prompt_tokens orelse return error.InvalidArg)[0..r.prompt_len];
    const prio = try decodePriority(r.priority);
    sched.submit(.{
        .request_id = r.request_id,
        .prompt_tokens = toks,
        .max_new_tokens = r.max_new_tokens,
        .priority = prio,
        .exclusive = (r.flags & sched_mod.SUBMIT_FLAG_EXCLUSIVE) != 0,
        .skip_prefix_cache = (r.flags & sched_mod.SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0,
        .speculative_enabled = (r.flags & sched_mod.SUBMIT_FLAG_SPECULATIVE) != 0,
        .transient_extra_bytes = r.transient_extra_bytes,
    }) catch |err| return fromSchedErr(err);
    return QB_OK;
}

fn schedulerPlanStepImpl(handle: ?*QbScheduler, out_plan: ?*QbStepPlan) ApiError!c_int {
    const sched = try asScheduler(handle);
    const out = out_plan orelse return error.InvalidArg;
    out.* = sched.planNextStep() catch |err| return fromSchedErr(err);
    return QB_OK;
}

fn schedulerCommitPrefillImpl(
    handle: ?*QbScheduler,
    slot_handle: u64,
    tokens_processed: u32,
    ssm_handle: u64,
) ApiError!c_int {
    const sched = try asScheduler(handle);
    sched.commitPrefill(Handle.fromU64(slot_handle), tokens_processed, ssm_handle) catch |err| return fromSchedErr(err);
    return QB_OK;
}

fn schedulerCommitDecodeImpl(
    handle: ?*QbScheduler,
    slot_handle: u64,
    accepted_tokens: ?[*]const i32,
    num_accepted: u32,
    hit_eos: bool,
    ssm_handle: u64,
    out_finished: ?*bool,
) ApiError!c_int {
    const sched = try asScheduler(handle);
    const toks: []const i32 = if (num_accepted == 0) &.{} else (accepted_tokens orelse return error.InvalidArg)[0..num_accepted];
    const finished = sched.commitDecode(Handle.fromU64(slot_handle), toks, hit_eos, ssm_handle) catch |err| return fromSchedErr(err);
    if (out_finished) |o| o.* = finished;
    return QB_OK;
}

fn schedulerRollbackImpl(
    handle: ?*QbScheduler,
    slot_handle: u64,
    rejected_tokens: u32,
    out_rollback: ?*QbRollbackResult,
) ApiError!c_int {
    const sched = try asScheduler(handle);
    const res = sched.rollbackSpeculative(Handle.fromU64(slot_handle), rejected_tokens) catch |err| return fromSchedErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

fn schedulerRecordStepImpl(handle: ?*QbScheduler, step_kind: u8, total_tokens: u32, elapsed_ns: u64) ApiError!c_int {
    const sched = try asScheduler(handle);
    const kind = try decodeStepKind(step_kind);
    sched.recordStepDuration(kind, total_tokens, elapsed_ns);
    return QB_OK;
}

fn schedulerSetReadyPlacesImpl(handle: ?*QbScheduler, places: u32) ApiError!c_int {
    const sched = try asScheduler(handle);
    sched.setReadyPlaces(places) catch |err| return fromSchedErr(err);
    return QB_OK;
}

fn schedulerCancelImpl(handle: ?*QbScheduler, request_id: u64) ApiError!c_int {
    const sched = try asScheduler(handle);
    const cancelled = sched.cancel(request_id) catch |err| return fromSchedErr(err);
    if (!cancelled) return error.NotFound;
    return QB_OK;
}

fn schedulerEvictCacheImpl(
    handle: ?*QbScheduler,
    want_bytes: u64,
    out_trim: ?*QbTrimResult,
) ApiError!c_int {
    const sched = try asScheduler(handle);
    const res = sched.evictFromCache(want_bytes) catch |err| return fromSchedErr(err);
    if (out_trim) |o| o.* = res;
    return QB_OK;
}

fn schedulerStatsImpl(handle: ?*const QbScheduler, out_stats: ?*QbSchedulerStats) ApiError!c_int {
    const sched = try asSchedulerConst(handle);
    const out = out_stats orelse return error.InvalidArg;
    out.* = sched.stats();
    return QB_OK;
}

// ── Error & Version Exports ──────────────────────────────────────────────────

pub export fn qb_last_error() callconv(.c) [*:0]const u8 {
    return Err.getCString();
}

pub export fn qb_version(out_ver: ?*QbVersion) callconv(.c) u32 {
    return Err.callValue(u32, versionImpl, .{out_ver});
}

pub export fn qb_version_string() callconv(.c) [*:0]const u8 {
    return Err.callValue([*:0]const u8, versionStringImpl, .{});
}

// ── Shared Ledger Exports (`qb_ledger_*`) ────────────────────────────────────

pub export fn qb_ledger_create(
    max_slots: u16,
    num_pages: u32,
    page_size: u32,
    bytes_per_page: u64,
    state_kinds: u32,
) callconv(.c) ?*QbLedger {
    return Err.callPtr(*QbLedger, "qb_ledger_create", ledgerCreateImpl, .{
        max_slots,
        num_pages,
        page_size,
        bytes_per_page,
        state_kinds,
    });
}

pub export fn qb_ledger_destroy(handle: ?*QbLedger) callconv(.c) c_int {
    return Err.callStatus("qb_ledger_destroy", mapApiErr, ledgerDestroyImpl, .{handle});
}

pub export fn qb_ledger_take_released_states(handle: ?*QbLedger, out_handles: ?[*]u64, max_handles: u32) callconv(.c) u32 {
    return Err.callOrDefault(u32, "qb_ledger_take_released_states", 0, ledgerTakeReleasedStatesImpl, .{
        handle,
        out_handles,
        max_handles,
    });
}

// ── Radix Prefix Cache Exports (`qb_radix_*`) ────────────────────────────────

pub export fn qb_radix_create(page_size: u32, bytes_per_page: u64, max_bytes: u64, state_kinds: u32) callconv(.c) ?*QbRadixCache {
    return Err.callPtr(*QbRadixCache, "qb_radix_create", radixCreateImpl, .{ page_size, bytes_per_page, max_bytes, state_kinds });
}

pub export fn qb_radix_destroy(handle: ?*QbRadixCache) callconv(.c) void {
    Err.callValue(void, radixDestroyImpl, .{handle});
}

pub export fn qb_radix_insert(
    handle: ?*QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
    page_ids: ?[*]const u32,
    num_pages: u32,
    ssm_checkpoint_id: u64,
    out_result: ?*QbInsertResult,
) callconv(.c) c_int {
    return Err.callStatus("qb_radix_insert", mapApiErr, radixInsertImpl, .{
        handle,
        tokens,
        num_tokens,
        page_ids,
        num_pages,
        ssm_checkpoint_id,
        out_result,
    });
}

pub export fn qb_radix_match(
    handle: ?*QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
    out_pages: ?[*]u32,
    max_pages: u32,
    out_match: ?*QbPrefixMatch,
) callconv(.c) c_int {
    return Err.callStatus("qb_radix_match", mapApiErr, radixMatchImpl, .{
        handle,
        tokens,
        num_tokens,
        out_pages,
        max_pages,
        out_match,
    });
}

pub export fn qb_radix_pin_match(
    handle: ?*QbRadixCache,
    match_ptr: ?*const QbPrefixMatch,
    out_pin_handle: ?*u64,
) callconv(.c) c_int {
    return Err.callStatus("qb_radix_pin_match", mapApiErr, radixPinMatchImpl, .{
        handle,
        match_ptr,
        out_pin_handle,
    });
}

pub export fn qb_radix_pin_chain(
    handle: ?*QbRadixCache,
    leaf_node: u64,
    out_pin_handle: ?*u64,
) callconv(.c) c_int {
    return Err.callStatus("qb_radix_pin_chain", mapApiErr, radixPinChainImpl, .{
        handle,
        leaf_node,
        out_pin_handle,
    });
}

pub export fn qb_radix_unpin_chain(handle: ?*QbRadixCache, pin_handle: u64) callconv(.c) c_int {
    return Err.callStatus("qb_radix_unpin_chain", mapApiErr, radixUnpinChainImpl, .{ handle, pin_handle });
}

pub export fn qb_radix_trim(
    handle: ?*QbRadixCache,
    want_bytes: u64,
    out_trim: ?*QbTrimResult,
) callconv(.c) c_int {
    return Err.callStatus("qb_radix_trim", mapApiErr, radixTrimImpl, .{
        handle,
        want_bytes,
        out_trim,
    });
}

pub export fn qb_radix_reclaimable_for(
    handle: ?*const QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
) callconv(.c) u64 {
    return Err.callOrDefault(u64, "qb_radix_reclaimable_for", 0, radixReclaimableForImpl, .{
        handle,
        tokens,
        num_tokens,
    });
}

pub export fn qb_radix_stats(handle: ?*const QbRadixCache, out_stats: ?*QbRadixStats) callconv(.c) c_int {
    return Err.callStatus("qb_radix_stats", mapApiErr, radixStatsImpl, .{ handle, out_stats });
}

// ── Slot Pool Exports (`qb_slot_*`) ──────────────────────────────────────────

pub export fn qb_slot_pool_create(
    max_slots: u16,
    total_pages: u32,
    page_size: u32,
    bytes_per_page: u64,
    state_kinds: u32,
) callconv(.c) ?*QbSlotPool {
    return Err.callPtr(*QbSlotPool, "qb_slot_pool_create", slotPoolCreateImpl, .{
        max_slots,
        total_pages,
        page_size,
        bytes_per_page,
        state_kinds,
    });
}

pub export fn qb_slot_pool_create_with_ledger(
    ledger: ?*QbLedger,
    max_slots: u16,
) callconv(.c) ?*QbSlotPool {
    return Err.callPtr(*QbSlotPool, "qb_slot_pool_create_with_ledger", slotPoolCreateWithLedgerImpl, .{
        ledger,
        max_slots,
    });
}

pub export fn qb_slot_pool_destroy(handle: ?*QbSlotPool) callconv(.c) void {
    Err.callValue(void, slotPoolDestroyImpl, .{handle});
}

pub export fn qb_slot_acquire(
    handle: ?*QbSlotPool,
    request_id: u64,
    prompt_tokens: ?[*]const i32,
    prompt_len: u32,
    max_new_tokens: u32,
    priority: u8,
    flags: u8,
    out_slot_handle: ?*u64,
) callconv(.c) c_int {
    return Err.callStatus("qb_slot_acquire", mapApiErr, slotAcquireImpl, .{
        handle,
        request_id,
        prompt_tokens,
        prompt_len,
        max_new_tokens,
        priority,
        flags,
        out_slot_handle,
    });
}

pub export fn qb_slot_transition(handle: ?*QbSlotPool, slot_handle: u64, new_phase: u8) callconv(.c) c_int {
    return Err.callStatus("qb_slot_transition", mapApiErr, slotTransitionImpl, .{
        handle,
        slot_handle,
        new_phase,
    });
}

pub export fn qb_slot_advance_prefill(
    handle: ?*QbSlotPool,
    slot_handle: u64,
    tokens_processed: u32,
    ssm_handle: u64,
) callconv(.c) c_int {
    return Err.callStatus("qb_slot_advance_prefill", mapApiErr, slotAdvancePrefillImpl, .{
        handle,
        slot_handle,
        tokens_processed,
        ssm_handle,
    });
}

pub export fn qb_slot_append_tokens(
    handle: ?*QbSlotPool,
    slot_handle: u64,
    tokens: ?[*]const i32,
    num_tokens: u32,
    ssm_handle: u64,
) callconv(.c) c_int {
    return Err.callStatus("qb_slot_append_tokens", mapApiErr, slotAppendTokensImpl, .{
        handle,
        slot_handle,
        tokens,
        num_tokens,
        ssm_handle,
    });
}

pub export fn qb_slot_rollback(
    handle: ?*QbSlotPool,
    slot_handle: u64,
    target_kv_len: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) c_int {
    return Err.callStatus("qb_slot_rollback", mapApiErr, slotRollbackImpl, .{
        handle,
        slot_handle,
        target_kv_len,
        out_rollback,
    });
}

pub export fn qb_slot_rewind_speculative(
    handle: ?*QbSlotPool,
    slot_handle: u64,
    rejected_tokens: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) c_int {
    return Err.callStatus("qb_slot_rewind_speculative", mapApiErr, slotRewindSpeculativeImpl, .{
        handle,
        slot_handle,
        rejected_tokens,
        out_rollback,
    });
}

pub export fn qb_slot_release(handle: ?*QbSlotPool, slot_handle: u64) callconv(.c) c_int {
    return Err.callStatus("qb_slot_release", mapApiErr, slotReleaseImpl, .{ handle, slot_handle });
}

pub export fn qb_slot_info(handle: ?*const QbSlotPool, slot_handle: u64, out_info: ?*QbSlotInfo) callconv(.c) c_int {
    return Err.callStatus("qb_slot_info", mapApiErr, slotInfoImpl, .{ handle, slot_handle, out_info });
}

pub export fn qb_slot_active_handles(handle: ?*const QbSlotPool, out_handles: ?[*]u64, max_handles: u32) callconv(.c) u32 {
    return Err.callOrDefault(u32, "qb_slot_active_handles", 0, slotActiveHandlesImpl, .{
        handle,
        out_handles,
        max_handles,
    });
}

pub export fn qb_slot_decoding_handles(handle: ?*const QbSlotPool, out_handles: ?[*]u64, max_handles: u32) callconv(.c) u32 {
    return Err.callOrDefault(u32, "qb_slot_decoding_handles", 0, slotDecodingHandlesImpl, .{
        handle,
        out_handles,
        max_handles,
    });
}

pub export fn qb_slot_pool_stats(handle: ?*const QbSlotPool, out_stats: ?*QbSlotPoolStats) callconv(.c) c_int {
    return Err.callStatus("qb_slot_pool_stats", mapApiErr, slotPoolStatsImpl, .{ handle, out_stats });
}

// ── Scheduler Exports (`qb_scheduler_*`) ─────────────────────────────────────

pub export fn qb_scheduler_config_default(out_cfg: ?*QbSchedulerConfig) callconv(.c) void {
    Err.callValue(void, schedulerConfigDefaultImpl, .{out_cfg});
}

pub export fn qb_scheduler_config_apply_post_weight_budget(
    cfg: ?*QbSchedulerConfig,
    total_budget_bytes: u64,
    weight_bytes: u64,
    fixed_scratch_bytes: u64,
) callconv(.c) void {
    Err.callValue(void, schedulerConfigApplyPostWeightBudgetImpl, .{
        cfg,
        total_budget_bytes,
        weight_bytes,
        fixed_scratch_bytes,
    });
}

pub export fn qb_scheduler_create(cfg_ptr: ?*const QbSchedulerConfig) callconv(.c) ?*QbScheduler {
    return Err.callPtr(*QbScheduler, "qb_scheduler_create", schedulerCreateImpl, .{cfg_ptr});
}

pub export fn qb_scheduler_create_with_ledger(
    cfg_ptr: ?*const QbSchedulerConfig,
    ledger: ?*QbLedger,
) callconv(.c) ?*QbScheduler {
    return Err.callPtr(*QbScheduler, "qb_scheduler_create_with_ledger", schedulerCreateWithLedgerImpl, .{
        cfg_ptr,
        ledger,
    });
}

pub export fn qb_scheduler_destroy(handle: ?*QbScheduler) callconv(.c) void {
    Err.callValue(void, schedulerDestroyImpl, .{handle});
}

pub export fn qb_scheduler_check_admission(
    handle: ?*const QbScheduler,
    prompt_tokens: ?[*]const i32,
    prompt_len: u32,
    max_new_tokens: u32,
    flags: u8,
    transient_extra_bytes: u64,
    out_bill: ?*QbBill,
) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_check_admission", mapApiErr, schedulerCheckAdmissionImpl, .{
        handle,
        prompt_tokens,
        prompt_len,
        max_new_tokens,
        flags,
        transient_extra_bytes,
        out_bill,
    });
}

pub export fn qb_scheduler_submit(handle: ?*QbScheduler, req_ptr: ?*const QbSubmitRequest) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_submit", mapApiErr, schedulerSubmitImpl, .{ handle, req_ptr });
}

pub export fn qb_scheduler_plan_step(handle: ?*QbScheduler, out_plan: ?*QbStepPlan) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_plan_step", mapApiErr, schedulerPlanStepImpl, .{ handle, out_plan });
}

pub export fn qb_scheduler_commit_prefill(
    handle: ?*QbScheduler,
    slot_handle: u64,
    tokens_processed: u32,
    ssm_handle: u64,
) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_commit_prefill", mapApiErr, schedulerCommitPrefillImpl, .{
        handle,
        slot_handle,
        tokens_processed,
        ssm_handle,
    });
}

pub export fn qb_scheduler_commit_decode(
    handle: ?*QbScheduler,
    slot_handle: u64,
    accepted_tokens: ?[*]const i32,
    num_accepted: u32,
    hit_eos: bool,
    ssm_handle: u64,
    out_finished: ?*bool,
) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_commit_decode", mapApiErr, schedulerCommitDecodeImpl, .{
        handle,
        slot_handle,
        accepted_tokens,
        num_accepted,
        hit_eos,
        ssm_handle,
        out_finished,
    });
}

pub export fn qb_scheduler_rollback(
    handle: ?*QbScheduler,
    slot_handle: u64,
    rejected_tokens: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_rollback", mapApiErr, schedulerRollbackImpl, .{
        handle,
        slot_handle,
        rejected_tokens,
        out_rollback,
    });
}

pub export fn qb_scheduler_record_step(handle: ?*QbScheduler, step_kind: u8, total_tokens: u32, elapsed_ns: u64) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_record_step", mapApiErr, schedulerRecordStepImpl, .{
        handle,
        step_kind,
        total_tokens,
        elapsed_ns,
    });
}

pub export fn qb_scheduler_set_ready_places(handle: ?*QbScheduler, places: u32) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_set_ready_places", mapApiErr, schedulerSetReadyPlacesImpl, .{ handle, places });
}

pub export fn qb_scheduler_cancel(handle: ?*QbScheduler, request_id: u64) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_cancel", mapApiErr, schedulerCancelImpl, .{ handle, request_id });
}

pub export fn qb_scheduler_evict_cache(
    handle: ?*QbScheduler,
    want_bytes: u64,
    out_trim: ?*QbTrimResult,
) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_evict_cache", mapApiErr, schedulerEvictCacheImpl, .{
        handle,
        want_bytes,
        out_trim,
    });
}

pub export fn qb_scheduler_take_released_states(handle: ?*QbScheduler, out_handles: ?[*]u64, max_handles: u32) callconv(.c) u32 {
    return Err.callOrDefault(u32, "qb_scheduler_take_released_states", 0, schedulerTakeReleasedStatesImpl, .{
        handle,
        out_handles,
        max_handles,
    });
}

pub export fn qb_scheduler_stats(handle: ?*const QbScheduler, out_stats: ?*QbSchedulerStats) callconv(.c) c_int {
    return Err.callStatus("qb_scheduler_stats", mapApiErr, schedulerStatsImpl, .{ handle, out_stats });
}
