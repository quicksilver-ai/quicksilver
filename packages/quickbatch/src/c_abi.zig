//! Pinned C ABI v2 for `quickbatch` (`libquickbatch` / any FFI consumer: C, C++, Rust, Swift, Python, Go).
//!
//! Exports:
//! - `qb_version`, `qb_version_string`
//! - `qb_ledger_*`    (single-owner KV validity ledger, stats, thread handoff)
//! - `qb_lease_*`     (external executor lease bind with table/COW copy-out + completion)
//! - `qb_radix_*`     (compressed-edge radix prefix cache borrowing `*QbLedger`)
//! - `qb_slot_*`      (KV/SSM slot pool borrowing `*QbLedger`, 64-bit `SeqHandle`s)
//! - `qb_scheduler_*` (continuous batching, admission control & B=1..64 step planner borrowing `*QbLedger`)
//!
//! Threading & ownership:
//! - A `QbLedger` is single-threaded and bound to its creator thread (or worker thread after
//!   `qb_ledger_release_owner` + `qb_ledger_claim_owner` with external happens-before ordering).
//!   Cross-thread mutations return `QB_ERR_WRONG_THREAD` (when `enforce_owner_thread != 0`).
//! - `qb_ledger_stats` reads lock-free atomic snapshots safe from any thread.
//! - Every `QbRadixCache`, `QbSlotPool`, and `QbScheduler` borrows the `*QbLedger` passed at
//!   creation; callers must destroy all borrowers before closing/destroying the `QbLedger`.

const std = @import("std");
const kv = @import("quicksilver").kv;
const radix_mod = @import("radix_cache.zig");
const slot_mod = @import("slot_pool.zig");
const sched_mod = @import("scheduler.zig");

const Ledger = kv.Ledger;
const SeqHandle = kv.SeqHandle;
const RadixPrefixCache = radix_mod.RadixPrefixCache;
const SlotPool = slot_mod.SlotPool;
const SlotPhase = slot_mod.SlotPhase;
const Scheduler = sched_mod.Scheduler;

// ── ABI Version & Status Codes ───────────────────────────────────────────────

pub const QB_ABI_VERSION: u32 = 2;
pub const QB_VERSION_MAJOR: u32 = 0;
pub const QB_VERSION_MINOR: u32 = 3;
pub const QB_VERSION_PATCH: u32 = 0;
pub const QB_VERSION_STRING: [:0]const u8 = "0.3.0";

pub const QB_OK: i32 = 0;
pub const QB_ERR_INVALID_ARG: i32 = -1;
pub const QB_ERR_OUT_OF_MEMORY: i32 = -2;
pub const QB_ERR_NOT_FOUND: i32 = -3;
pub const QB_ERR_INVALID_STATE: i32 = -4;
pub const QB_ERR_CAPACITY_FULL: i32 = -5;
pub const QB_ERR_REFUSED_MEMORY: i32 = -6;
pub const QB_ERR_STALE_HANDLE: i32 = -7;
pub const QB_ERR_DUPLICATE_ID: i32 = -8;
pub const QB_ERR_ACTIVE_LEASE: i32 = -9;
pub const QB_ERR_WRONG_QUEUE: i32 = -10;
pub const QB_ERR_WRONG_THREAD: i32 = -11;
pub const QB_ERR_BUFFER_TOO_SMALL: i32 = -12;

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

pub const QbLedgerConfig = extern struct {
    max_slots: u32 = 64,
    num_pages: u32 = 4096,
    page_size: u32 = 16,
    contiguous_mode: u8 = 0,
    enforce_owner_thread: u8 = 1,
    _pad0: [2]u8 = .{ 0, 0 },
    bytes_per_page: u64 = 4096,
};

pub const QbLedgerStats = kv.LedgerStats;

pub const QbBindItem = extern struct {
    seq_handle: u64 = 0,
    tokens: ?[*]const i32 = null,
    append: u32 = 0,
    _pad0: u32 = 0,
};

pub const QbCowCopy = extern struct {
    src_page: u32 = 0,
    dst_page: u32 = 0,
    copy_tokens: u32 = 0,
    _pad0: u32 = 0,
};

pub const QbLeaseOut = extern struct {
    lease_id: u64 = 0,
    max_pages: u32 = 0,
    block_table_count: u32 = 0,
    slot_mapping_count: u32 = 0,
    seq_lens_count: u32 = 0,
    cow_copy_count: u32 = 0,
    _pad0: u32 = 0,
};

pub const QbLeaseBuffers = extern struct {
    block_tables: ?[*]i32 = null,
    block_tables_cap: u32 = 0,
    _pad0: u32 = 0,
    slot_mapping: ?[*]i32 = null,
    slot_mapping_cap: u32 = 0,
    _pad1: u32 = 0,
    seq_lens: ?[*]i32 = null,
    seq_lens_cap: u32 = 0,
    _pad2: u32 = 0,
    cow_copies: ?[*]QbCowCopy = null,
    cow_copies_cap: u32 = 0,
    _pad3: u32 = 0,
};

pub const QbSubmitRequest = extern struct {
    request_id: u64 = 0,
    prompt_tokens: ?[*]const i32 = null,
    prompt_len: u32 = 0,
    max_new_tokens: u32 = 0,
    priority: u8 = @intFromEnum(sched_mod.Priority.normal),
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
    if (@sizeOf(QbVersion) != 16) @compileError("QbVersion ABI size mismatch");
    if (@offsetOf(QbVersion, "patch") != 12) @compileError("QbVersion.patch offset mismatch");

    if (@sizeOf(QbLedgerConfig) != 24) @compileError("QbLedgerConfig ABI size mismatch");
    if (@offsetOf(QbLedgerConfig, "bytes_per_page") != 16) @compileError("QbLedgerConfig.bytes_per_page offset mismatch");

    if (@sizeOf(QbLedgerStats) != 56) @compileError("QbLedgerStats ABI size mismatch");
    if (@offsetOf(QbLedgerStats, "bytes_per_page") != 48) @compileError("QbLedgerStats.bytes_per_page offset mismatch");

    if (@sizeOf(QbCowCopy) != 16) @compileError("QbCowCopy ABI size mismatch");
    if (@offsetOf(QbCowCopy, "copy_tokens") != 8) @compileError("QbCowCopy.copy_tokens offset mismatch");

    if (@sizeOf(QbLeaseOut) != 32) @compileError("QbLeaseOut ABI size mismatch");
    if (@offsetOf(QbLeaseOut, "cow_copy_count") != 24) @compileError("QbLeaseOut.cow_copy_count offset mismatch");

    if (@sizeOf(QbBill) != 40) @compileError("QbBill ABI size mismatch");
    if (@offsetOf(QbBill, "reclaimable") != 24) @compileError("QbBill.reclaimable offset mismatch");
    if (@offsetOf(QbBill, "chunk") != 32) @compileError("QbBill.chunk offset mismatch");

    if (@sizeOf(QbPrefixMatch) != 32) @compileError("QbPrefixMatch ABI size mismatch");
    if (@offsetOf(QbPrefixMatch, "exact_node_boundary") != 16) @compileError("QbPrefixMatch.exact_node_boundary offset mismatch");
    if (@offsetOf(QbPrefixMatch, "ssm_checkpoint_id") != 24) @compileError("QbPrefixMatch.ssm_checkpoint_id offset mismatch");

    if (@sizeOf(QbInsertResult) != 24) @compileError("QbInsertResult ABI size mismatch");
    if (@offsetOf(QbInsertResult, "inserted_bytes") != 16) @compileError("QbInsertResult.inserted_bytes offset mismatch");

    if (@sizeOf(QbTrimResult) != 16) @compileError("QbTrimResult ABI size mismatch");
    if (@offsetOf(QbTrimResult, "evicted_nodes") != 12) @compileError("QbTrimResult.evicted_nodes offset mismatch");

    if (@sizeOf(QbRadixStats) != 48) @compileError("QbRadixStats ABI size mismatch");
    if (@offsetOf(QbRadixStats, "page_size") != 40) @compileError("QbRadixStats.page_size offset mismatch");

    if (@sizeOf(QbRollbackResult) != 24) @compileError("QbRollbackResult ABI size mismatch");
    if (@offsetOf(QbRollbackResult, "restored_ssm_handle") != 16) @compileError("QbRollbackResult.restored_ssm_handle offset mismatch");

    if (@sizeOf(QbSlotInfo) != 56) @compileError("QbSlotInfo ABI size mismatch");
    if (@offsetOf(QbSlotInfo, "seq_handle") != 8) @compileError("QbSlotInfo.seq_handle offset mismatch");
    if (@offsetOf(QbSlotInfo, "kv_page_count") != 48) @compileError("QbSlotInfo.kv_page_count offset mismatch");

    if (@sizeOf(QbSlotPoolStats) != 32) @compileError("QbSlotPoolStats ABI size mismatch");
    if (@offsetOf(QbSlotPoolStats, "page_size") != 24) @compileError("QbSlotPoolStats.page_size offset mismatch");

    if (@sizeOf(QbSchedulerConfig) != 56) @compileError("QbSchedulerConfig ABI size mismatch");
    if (@offsetOf(QbSchedulerConfig, "bytes_per_page") != 32) @compileError("QbSchedulerConfig.bytes_per_page offset mismatch");
    if (@offsetOf(QbSchedulerConfig, "radix_max_bytes") != 48) @compileError("QbSchedulerConfig.radix_max_bytes offset mismatch");

    if (@sizeOf(QbStepItem) != 40) @compileError("QbStepItem ABI size mismatch");
    if (@offsetOf(QbStepItem, "seq_handle") != 8) @compileError("QbStepItem.seq_handle offset mismatch");
    if (@offsetOf(QbStepItem, "ssm_checkpoint_handle") != 32) @compileError("QbStepItem.ssm_checkpoint_handle offset mismatch");

    if (@sizeOf(QbStepPlan) != 2584) @compileError("QbStepPlan ABI size mismatch");
    if (@offsetOf(QbStepPlan, "evicted_bytes") != 16) @compileError("QbStepPlan.evicted_bytes offset mismatch");
    if (@offsetOf(QbStepPlan, "items") != 24) @compileError("QbStepPlan.items offset mismatch");

    if (@sizeOf(QbSchedulerStats) != 64) @compileError("QbSchedulerStats ABI size mismatch");
    if (@offsetOf(QbSchedulerStats, "available_memory_bytes") != 56) @compileError("QbSchedulerStats.available_memory_bytes offset mismatch");

    if (@sizeOf(usize) == 8) {
        if (@sizeOf(QbBindItem) != 24) @compileError("QbBindItem ABI size mismatch");
        if (@offsetOf(QbBindItem, "append") != 16) @compileError("QbBindItem.append offset mismatch");
        if (@sizeOf(QbLeaseBuffers) != 64) @compileError("QbLeaseBuffers ABI size mismatch");
        if (@offsetOf(QbLeaseBuffers, "cow_copies") != 48) @compileError("QbLeaseBuffers.cow_copies offset mismatch");
        if (@sizeOf(QbSubmitRequest) != 40) @compileError("QbSubmitRequest ABI size mismatch");
        if (@offsetOf(QbSubmitRequest, "transient_extra_bytes") != 32) @compileError("QbSubmitRequest.transient_extra_bytes offset mismatch");
    }
}

// ── Internal Cast & Error Translation Helpers ────────────────────────────────

fn asLedger(raw: ?*QbLedger) ?*Ledger {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asLedgerConst(raw: ?*const QbLedger) ?*const Ledger {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asRadix(raw: ?*QbRadixCache) ?*RadixPrefixCache {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asRadixConst(raw: ?*const QbRadixCache) ?*const RadixPrefixCache {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asSlotPool(raw: ?*QbSlotPool) ?*SlotPool {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asSlotPoolConst(raw: ?*const QbSlotPool) ?*const SlotPool {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asScheduler(raw: ?*QbScheduler) ?*Scheduler {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn asSchedulerConst(raw: ?*const QbScheduler) ?*const Scheduler {
    const p = raw orelse return null;
    return @ptrCast(@alignCast(p));
}

fn mapLedgerErr(err: kv.Error) i32 {
    return switch (err) {
        error.InvalidConfig, error.InvalidArgument, error.InvalidRewind, error.DuplicateSequence, error.SequenceTooLong, error.TokenMismatch, error.InvalidPage, error.InvalidLease => QB_ERR_INVALID_ARG,
        error.StaleHandle => QB_ERR_STALE_HANDLE,
        error.InvalidState => QB_ERR_INVALID_STATE,
        error.ActiveLease => QB_ERR_ACTIVE_LEASE,
        error.PoolExhausted, error.OutOfPages => QB_ERR_CAPACITY_FULL,
        error.WrongQueue => QB_ERR_WRONG_QUEUE,
        error.WrongThread => QB_ERR_WRONG_THREAD,
        error.OutOfMemory => QB_ERR_OUT_OF_MEMORY,
    };
}

fn mapRadixErr(err: radix_mod.Error) i32 {
    return switch (err) {
        error.InvalidConfig, error.InvalidPage, error.SequenceTooLong => QB_ERR_INVALID_ARG,
        error.StaleHandle => QB_ERR_STALE_HANDLE,
        error.InvalidState => QB_ERR_INVALID_STATE,
        error.ActiveLease => QB_ERR_ACTIVE_LEASE,
        error.WrongThread => QB_ERR_WRONG_THREAD,
        error.OutOfMemory => QB_ERR_OUT_OF_MEMORY,
    };
}

fn mapSlotErr(err: slot_mod.Error) i32 {
    return switch (err) {
        error.InvalidConfig, error.InvalidPage, error.InvalidRollback, error.SequenceTooLong => QB_ERR_INVALID_ARG,
        error.StaleHandle => QB_ERR_STALE_HANDLE,
        error.InvalidState, error.InvalidTransition => QB_ERR_INVALID_STATE,
        error.ActiveLease => QB_ERR_ACTIVE_LEASE,
        error.PoolExhausted, error.OutOfKvPages => QB_ERR_CAPACITY_FULL,
        error.WrongThread => QB_ERR_WRONG_THREAD,
        error.OutOfMemory => QB_ERR_OUT_OF_MEMORY,
    };
}

fn mapSchedErr(err: sched_mod.Error) i32 {
    return switch (err) {
        error.InvalidConfig, error.InvalidRequest => QB_ERR_INVALID_ARG,
        error.DuplicateRequestId => QB_ERR_DUPLICATE_ID,
        error.RequestNotFound => QB_ERR_NOT_FOUND,
        error.StaleHandle => QB_ERR_STALE_HANDLE,
        error.InvalidPhase => QB_ERR_INVALID_STATE,
        error.ActiveLease => QB_ERR_ACTIVE_LEASE,
        error.RefusedMemory => QB_ERR_REFUSED_MEMORY,
        error.OutOfKvPages => QB_ERR_CAPACITY_FULL,
        error.WrongThread => QB_ERR_WRONG_THREAD,
        error.OutOfMemory => QB_ERR_OUT_OF_MEMORY,
    };
}

fn decodePriority(raw: u8) ?sched_mod.Priority {
    return switch (raw) {
        0 => .background,
        1 => .normal,
        2 => .high,
        else => null,
    };
}

fn decodeSlotPhase(raw: u8) ?SlotPhase {
    return switch (raw) {
        0 => .free,
        1 => .prefilling,
        2 => .decoding,
        3 => .finishing,
        else => null,
    };
}

fn decodeStepKind(raw: u8) ?sched_mod.StepKind {
    return switch (raw) {
        0 => .idle,
        1 => .prefill_chunk,
        2 => .decode_batch,
        else => null,
    };
}

// ── Version Exports ──────────────────────────────────────────────────────────

pub export fn qb_version(out_ver: ?*QbVersion) callconv(.c) u32 {
    if (out_ver) |v| {
        v.* = .{};
    }
    return QB_ABI_VERSION;
}

pub export fn qb_version_string() callconv(.c) [*:0]const u8 {
    return QB_VERSION_STRING.ptr;
}

// ── Ledger Exports (`qb_ledger_*`) ───────────────────────────────────────────

pub export fn qb_ledger_config_default(out_cfg: ?*QbLedgerConfig) callconv(.c) void {
    const out = out_cfg orelse return;
    out.* = .{};
}

pub export fn qb_ledger_create(cfg_ptr: ?*const QbLedgerConfig) callconv(.c) ?*QbLedger {
    const cfg: QbLedgerConfig = if (cfg_ptr) |p| p.* else .{};
    const ptr = std.heap.c_allocator.create(Ledger) catch return null;
    ptr.* = Ledger.init(std.heap.c_allocator, .{
        .max_slots = cfg.max_slots,
        .num_pages = cfg.num_pages,
        .page_size = cfg.page_size,
        .bytes_per_page = cfg.bytes_per_page,
        .contiguous_mode = cfg.contiguous_mode != 0,
        .enforce_owner_thread = cfg.enforce_owner_thread != 0,
    }) catch {
        std.heap.c_allocator.destroy(ptr);
        return null;
    };
    return @ptrCast(ptr);
}

pub export fn qb_ledger_close(handle: ?*QbLedger) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    ledger.close() catch |err| return mapLedgerErr(err);
    return QB_OK;
}

/// Destroy a `QbLedger`. Callers must complete all active leases and destroy all borrowing
/// handles (`QbScheduler`, `QbSlotPool`, `QbRadixCache`) first; refuses silently (fails safe
/// without UAF) if any lease is still active.
pub export fn qb_ledger_destroy(handle: ?*QbLedger) callconv(.c) void {
    const ledger = asLedger(handle) orelse return;
    if (ledger.activeLeaseCount() != 0) return;
    ledger.deinit();
    std.heap.c_allocator.destroy(ledger);
}

pub export fn qb_ledger_bind_queue(handle: ?*QbLedger, queue_id: u64) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    ledger.bindQueue(queue_id) catch |err| return mapLedgerErr(err);
    return QB_OK;
}

pub export fn qb_ledger_release_owner(handle: ?*QbLedger) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    ledger.releaseOwnerForHandoff() catch |err| return mapLedgerErr(err);
    return QB_OK;
}

pub export fn qb_ledger_claim_owner(handle: ?*QbLedger) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    ledger.claimOwnerThread() catch |err| return mapLedgerErr(err);
    return QB_OK;
}

pub export fn qb_ledger_open(handle: ?*QbLedger, out_seq_handle: ?*u64) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_seq_handle orelse return QB_ERR_INVALID_ARG;
    const seq = ledger.open() catch |err| return mapLedgerErr(err);
    out.* = seq.toU64();
    return QB_OK;
}

pub export fn qb_ledger_rewind(
    handle: ?*QbLedger,
    seq_handle: u64,
    target_len: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    const rw = ledger.rewind(SeqHandle.fromU64(seq_handle), target_len) catch |err| return mapLedgerErr(err);
    if (out_rollback) |o| {
        o.* = .{
            .new_kv_len = rw.new_len,
            .rewound_tokens = rw.rewound_tokens,
            .freed_pages = rw.freed_pages,
            .checkpoint_pos = 0,
            .restored_ssm_handle = 0,
        };
    }
    return QB_OK;
}

pub export fn qb_ledger_end(handle: ?*QbLedger, seq_handle: u64) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    _ = ledger.end(SeqHandle.fromU64(seq_handle), 0, null) catch |err| return mapLedgerErr(err);
    return QB_OK;
}

pub export fn qb_ledger_seq_len(handle: ?*const QbLedger, seq_handle: u64, out_len: ?*u32) callconv(.c) i32 {
    const ledger = asLedgerConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_len orelse return QB_ERR_INVALID_ARG;
    out.* = ledger.seqLen(SeqHandle.fromU64(seq_handle)) catch |err| return mapLedgerErr(err);
    return QB_OK;
}

pub export fn qb_ledger_stats(handle: ?*const QbLedger, out_stats: ?*QbLedgerStats) callconv(.c) i32 {
    const ledger = asLedgerConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_stats orelse return QB_ERR_INVALID_ARG;
    out.* = ledger.statsAtomic();
    return QB_OK;
}

// ── External Executor Lease Exports (`qb_lease_*`) ───────────────────────────

/// Bind an execution lease on `ledger` for `queue_id != 0` and copy out `block_tables`,
/// `slot_mapping`, `seq_lens`, and `cow_copies` into caller-owned `out_bufs`.
///
/// Phase-1 all-or-nothing: validates handles, queue, page capacity, AND caller buffer capacities
/// via `Ledger.planBind` before mutating the ledger. If any output buffer is too small, fills
/// `out_lease` with `lease_id = 0` and required capacities, and returns `QB_ERR_BUFFER_TOO_SMALL`
/// with zero ledger mutations.
pub export fn qb_lease_bind(
    handle: ?*QbLedger,
    queue_id: u64,
    items_ptr: ?[*]const QbBindItem,
    item_count: u32,
    out_bufs: ?*QbLeaseBuffers,
    out_lease: ?*QbLeaseOut,
) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_lease orelse return QB_ERR_INVALID_ARG;
    if (queue_id == 0 or item_count == 0) return QB_ERR_INVALID_ARG;
    const raw_items = (items_ptr orelse return QB_ERR_INVALID_ARG)[0..item_count];

    ledger.checkOwnerThread() catch |err| return mapLedgerErr(err);

    var stack_items: [sched_mod.MAX_BATCH_SIZE]kv.BindItem = undefined;
    var heap_items: ?[]kv.BindItem = null;
    defer if (heap_items) |h| std.heap.c_allocator.free(h);

    const bind_items: []kv.BindItem = if (item_count <= stack_items.len)
        stack_items[0..item_count]
    else blk: {
        const h = std.heap.c_allocator.alloc(kv.BindItem, item_count) catch return QB_ERR_OUT_OF_MEMORY;
        heap_items = h;
        break :blk h;
    };

    for (raw_items, 0..) |it, i| {
        const toks: []const i32 = if (it.append == 0)
            &.{}
        else
            (it.tokens orelse return QB_ERR_INVALID_ARG)[0..it.append];
        bind_items[i] = .{
            .seq = SeqHandle.fromU64(it.seq_handle),
            .append = it.append,
            .tokens = toks,
        };
    }

    const plan = ledger.planBind(bind_items, .{}, null) catch |err| return mapLedgerErr(err);
    const bt_count: u32 = item_count * plan.table_max_pages;
    out.* = .{
        .lease_id = 0,
        .max_pages = plan.table_max_pages,
        .block_table_count = bt_count,
        .slot_mapping_count = plan.total_appends,
        .seq_lens_count = item_count,
        .cow_copy_count = plan.cow_count,
    };

    const bufs = out_bufs orelse return QB_ERR_BUFFER_TOO_SMALL;
    if ((bt_count > 0 and (bufs.block_tables == null or bufs.block_tables_cap < bt_count)) or
        (plan.total_appends > 0 and (bufs.slot_mapping == null or bufs.slot_mapping_cap < plan.total_appends)) or
        (bufs.seq_lens == null or bufs.seq_lens_cap < item_count) or
        (plan.cow_count > 0 and (bufs.cow_copies == null or bufs.cow_copies_cap < plan.cow_count)))
    {
        return QB_ERR_BUFFER_TOO_SMALL;
    }

    const lease_id = ledger.bind(queue_id, bind_items, .{}) catch |err| return mapLedgerErr(err);
    const view = ledger.leaseView(lease_id) orelse unreachable;

    if (view.block_tables.len > 0) {
        @memcpy(bufs.block_tables.?[0..view.block_tables.len], view.block_tables);
    }
    if (view.slot_mapping.len > 0) {
        @memcpy(bufs.slot_mapping.?[0..view.slot_mapping.len], view.slot_mapping);
    }
    if (view.seq_lens.len > 0) {
        @memcpy(bufs.seq_lens.?[0..view.seq_lens.len], view.seq_lens);
    }
    if (view.cow_copies.len > 0) {
        const dst_cows = bufs.cow_copies.?[0..view.cow_copies.len];
        for (view.cow_copies, 0..) |c, i| {
            dst_cows[i] = .{
                .src_page = c.src_page,
                .dst_page = c.dst_page,
                .copy_tokens = c.copy_tokens,
            };
        }
    }

    out.lease_id = lease_id;
    return QB_OK;
}

/// Complete a lease bound via `qb_lease_bind`. Idempotent per `lease_id`.
/// `ok == true` advances committed lengths in bind order; `ok == false` marks writing sequences `.failed`.
pub export fn qb_lease_complete(handle: ?*QbLedger, lease_id: u64, ok: bool) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    ledger.complete(lease_id, if (ok) .ok else .failed) catch |err| return mapLedgerErr(err);
    return QB_OK;
}

/// Cancel an unsubmitted trailing lease bound via `qb_lease_bind` (rolls back tail pages & COW).
pub export fn qb_lease_cancel(handle: ?*QbLedger, lease_id: u64) callconv(.c) i32 {
    const ledger = asLedger(handle) orelse return QB_ERR_INVALID_ARG;
    ledger.complete(lease_id, .cancelled) catch |err| return mapLedgerErr(err);
    return QB_OK;
}

// ── Radix Prefix Cache Exports (`qb_radix_*`) ────────────────────────────────

pub export fn qb_radix_create(
    ledger_handle: ?*QbLedger,
    bytes_per_page: u64,
    max_bytes: u64,
) callconv(.c) ?*QbRadixCache {
    const ledger = asLedger(ledger_handle) orelse return null;
    const ptr = std.heap.c_allocator.create(RadixPrefixCache) catch return null;
    ptr.* = RadixPrefixCache.initWithConfig(std.heap.c_allocator, ledger, bytes_per_page, max_bytes) catch {
        std.heap.c_allocator.destroy(ptr);
        return null;
    };
    return @ptrCast(ptr);
}

pub export fn qb_radix_destroy(handle: ?*QbRadixCache) callconv(.c) void {
    const cache = asRadix(handle) orelse return;
    cache.deinit();
    std.heap.c_allocator.destroy(cache);
}

/// Insert full committed pages from `seq_handle` (clamped to `min(max_tokens, ledger.seqLen)`)
/// into the radix cache, retaining ledger `radix_refs` (`B03`, `B11`).
pub export fn qb_radix_insert(
    handle: ?*QbRadixCache,
    seq_handle: u64,
    max_tokens: u32,
    ssm_checkpoint_id: u64,
    out_result: ?*QbInsertResult,
) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    const res = cache.insertFromSeq(SeqHandle.fromU64(seq_handle), max_tokens, ssm_checkpoint_id) catch |err| return mapRadixErr(err);
    if (out_result) |o| o.* = res;
    return QB_OK;
}

/// Match `tokens`, pin the matched radix chain, and attach token-verified pages onto `seq_handle`
/// via `Ledger.attachPrefix` (`B04`, `B11`, `E07`). Never exposes raw page IDs.
/// Requires non-null `out_match` so the caller always receives `leaf_node` for `qb_radix_unpin_chain`.
pub export fn qb_radix_attach(
    handle: ?*QbRadixCache,
    seq_handle: u64,
    tokens: ?[*]const i32,
    num_tokens: u32,
    out_match: ?*QbPrefixMatch,
) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_match orelse return QB_ERR_INVALID_ARG;
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return QB_ERR_INVALID_ARG)[0..num_tokens];
    _ = cache.attachPrefixToSeq(SeqHandle.fromU64(seq_handle), tok_slice, out) catch |err| return mapRadixErr(err);
    return QB_OK;
}

pub export fn qb_radix_pin_chain(handle: ?*QbRadixCache, leaf_node: u32) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    cache.pinChain(leaf_node);
    return QB_OK;
}

pub export fn qb_radix_unpin_chain(handle: ?*QbRadixCache, leaf_node: u32) callconv(.c) i32 {
    const cache = asRadix(handle) orelse return QB_ERR_INVALID_ARG;
    cache.unpinChain(leaf_node);
    return QB_OK;
}

/// Evict unpinned LRU entries up to `want_bytes`, releasing ledger `radix_refs` directly.
/// Returns freed bytes (never raw page IDs, `B11`). Optionally fills `out_trim`.
pub export fn qb_radix_trim(
    handle: ?*QbRadixCache,
    want_bytes: u64,
    out_trim: ?*QbTrimResult,
) callconv(.c) u64 {
    if (out_trim) |o| o.* = .{};
    const cache = asRadix(handle) orelse return 0;
    const res = cache.trimSummary(want_bytes) catch return 0;
    if (out_trim) |o| o.* = res;
    return res.freed_bytes;
}

pub export fn qb_radix_reclaimable_for(
    handle: ?*const QbRadixCache,
    tokens: ?[*]const i32,
    num_tokens: u32,
) callconv(.c) u64 {
    const cache = asRadixConst(handle) orelse return 0;
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return 0)[0..num_tokens];
    return cache.reclaimableBytesFor(tok_slice);
}

pub export fn qb_radix_stats(handle: ?*const QbRadixCache, out_stats: ?*QbRadixStats) callconv(.c) i32 {
    const cache = asRadixConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_stats orelse return QB_ERR_INVALID_ARG;
    out.* = cache.stats();
    return QB_OK;
}

// ── Slot Pool Exports (`qb_slot_*`) ──────────────────────────────────────────

pub export fn qb_slot_pool_create(
    ledger_handle: ?*QbLedger,
    max_slots: u32,
    bytes_per_page: u64,
) callconv(.c) ?*QbSlotPool {
    const ledger = asLedger(ledger_handle) orelse return null;
    const ptr = std.heap.c_allocator.create(SlotPool) catch return null;
    ptr.* = SlotPool.init(std.heap.c_allocator, ledger, .{
        .max_slots = max_slots,
        .bytes_per_page = bytes_per_page,
    }) catch {
        std.heap.c_allocator.destroy(ptr);
        return null;
    };
    return @ptrCast(ptr);
}

pub export fn qb_slot_pool_destroy(handle: ?*QbSlotPool) callconv(.c) void {
    const pool = asSlotPool(handle) orelse return;
    pool.deinit();
    std.heap.c_allocator.destroy(pool);
}

pub export fn qb_slot_acquire(
    handle: ?*QbSlotPool,
    request_id: u64,
    prompt_tokens: ?[*]const i32,
    prompt_len: u32,
    max_new_tokens: u32,
    priority: u8,
    flags: u8,
    out_seq_handle: ?*u64,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_seq_handle orelse return QB_ERR_INVALID_ARG;
    if (prompt_len == 0) return QB_ERR_INVALID_ARG;
    const toks = (prompt_tokens orelse return QB_ERR_INVALID_ARG)[0..prompt_len];
    const seq = pool.acquire(request_id, toks, max_new_tokens, priority, flags) catch |err| return mapSlotErr(err);
    out.* = seq.toU64();
    return QB_OK;
}

pub export fn qb_slot_transition(handle: ?*QbSlotPool, seq_handle: u64, new_phase: u8) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const phase = decodeSlotPhase(new_phase) orelse return QB_ERR_INVALID_ARG;
    pool.transition(SeqHandle.fromU64(seq_handle), phase) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_advance_prefill(
    handle: ?*QbSlotPool,
    seq_handle: u64,
    tokens_processed: u32,
    ssm_handle: u64,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    pool.advancePrefill(SeqHandle.fromU64(seq_handle), tokens_processed, ssm_handle) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_append_tokens(
    handle: ?*QbSlotPool,
    seq_handle: u64,
    tokens: ?[*]const i32,
    num_tokens: u32,
    ssm_handle: u64,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const tok_slice: []const i32 = if (num_tokens == 0) &.{} else (tokens orelse return QB_ERR_INVALID_ARG)[0..num_tokens];
    pool.appendDecodedTokens(SeqHandle.fromU64(seq_handle), tok_slice, ssm_handle) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_rollback(
    handle: ?*QbSlotPool,
    seq_handle: u64,
    target_kv_len: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const res = pool.rollbackTo(SeqHandle.fromU64(seq_handle), target_kv_len) catch |err| return mapSlotErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_slot_rewind_speculative(
    handle: ?*QbSlotPool,
    seq_handle: u64,
    rejected_tokens: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    const res = pool.rewindSpeculative(SeqHandle.fromU64(seq_handle), rejected_tokens) catch |err| return mapSlotErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_slot_release(handle: ?*QbSlotPool, seq_handle: u64) callconv(.c) i32 {
    const pool = asSlotPool(handle) orelse return QB_ERR_INVALID_ARG;
    _ = pool.releaseImmediate(SeqHandle.fromU64(seq_handle)) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_info(handle: ?*const QbSlotPool, seq_handle: u64, out_info: ?*QbSlotInfo) callconv(.c) i32 {
    const pool = asSlotPoolConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_info orelse return QB_ERR_INVALID_ARG;
    out.* = pool.slotInfo(SeqHandle.fromU64(seq_handle)) catch |err| return mapSlotErr(err);
    return QB_OK;
}

pub export fn qb_slot_active_handles(handle: ?*const QbSlotPool, out_handles: ?[*]u64, max_handles: u32) callconv(.c) u32 {
    const pool = asSlotPoolConst(handle) orelse return 0;
    const src = pool.activeSlots();
    if (out_handles) |dst| {
        const n = @min(src.len, max_handles);
        for (src[0..n], 0..) |h, i| {
            dst[i] = h.toU64();
        }
    }
    return @intCast(src.len);
}

pub export fn qb_slot_decoding_handles(handle: ?*const QbSlotPool, out_handles: ?[*]u64, max_handles: u32) callconv(.c) u32 {
    const pool = asSlotPoolConst(handle) orelse return 0;
    const src = pool.decodingSlots();
    if (out_handles) |dst| {
        const n = @min(src.len, max_handles);
        for (src[0..n], 0..) |h, i| {
            dst[i] = h.toU64();
        }
    }
    return @intCast(src.len);
}

pub export fn qb_slot_pool_stats(handle: ?*const QbSlotPool, out_stats: ?*QbSlotPoolStats) callconv(.c) i32 {
    const pool = asSlotPoolConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_stats orelse return QB_ERR_INVALID_ARG;
    out.* = pool.stats();
    return QB_OK;
}

// ── Scheduler Exports (`qb_scheduler_*`) ─────────────────────────────────────

pub export fn qb_scheduler_config_default(out_cfg: ?*QbSchedulerConfig) callconv(.c) void {
    const out = out_cfg orelse return;
    out.* = .{};
}

pub export fn qb_scheduler_create(
    ledger_handle: ?*QbLedger,
    cfg_ptr: ?*const QbSchedulerConfig,
) callconv(.c) ?*QbScheduler {
    const ledger = asLedger(ledger_handle) orelse return null;
    const cfg: QbSchedulerConfig = if (cfg_ptr) |p| p.* else .{};
    const ptr = std.heap.c_allocator.create(Scheduler) catch return null;
    ptr.* = Scheduler.init(std.heap.c_allocator, ledger, cfg) catch {
        std.heap.c_allocator.destroy(ptr);
        return null;
    };
    return @ptrCast(ptr);
}

pub export fn qb_scheduler_destroy(handle: ?*QbScheduler) callconv(.c) void {
    const sched = asScheduler(handle) orelse return;
    sched.deinit();
    std.heap.c_allocator.destroy(sched);
}

pub export fn qb_scheduler_check_admission(
    handle: ?*const QbScheduler,
    prompt_tokens: ?[*]const i32,
    prompt_len: u32,
    max_new_tokens: u32,
    flags: u8,
    transient_extra_bytes: u64,
    out_bill: ?*QbBill,
) callconv(.c) i32 {
    const sched = asSchedulerConst(handle) orelse return QB_ERR_INVALID_ARG;
    if (prompt_len == 0) return QB_ERR_INVALID_ARG;
    const toks = (prompt_tokens orelse return QB_ERR_INVALID_ARG)[0..prompt_len];
    const skip_cache = (flags & sched_mod.SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
    const verdict = sched.checkAdmission(toks, max_new_tokens, skip_cache, transient_extra_bytes, out_bill);
    return @intFromEnum(verdict);
}

pub export fn qb_scheduler_submit(handle: ?*QbScheduler, req_ptr: ?*const QbSubmitRequest) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const r = req_ptr orelse return QB_ERR_INVALID_ARG;
    if (r.prompt_len == 0) return QB_ERR_INVALID_ARG;
    const toks = (r.prompt_tokens orelse return QB_ERR_INVALID_ARG)[0..r.prompt_len];
    const prio = decodePriority(r.priority) orelse return QB_ERR_INVALID_ARG;
    sched.submit(.{
        .request_id = r.request_id,
        .prompt_tokens = toks,
        .max_new_tokens = r.max_new_tokens,
        .priority = prio,
        .exclusive = (r.flags & sched_mod.SUBMIT_FLAG_EXCLUSIVE) != 0,
        .skip_prefix_cache = (r.flags & sched_mod.SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0,
        .speculative_enabled = (r.flags & sched_mod.SUBMIT_FLAG_SPECULATIVE) != 0,
        .transient_extra_bytes = r.transient_extra_bytes,
    }) catch |err| return mapSchedErr(err);
    return QB_OK;
}

pub export fn qb_scheduler_plan_step(handle: ?*QbScheduler, out_plan: ?*QbStepPlan) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_plan orelse return QB_ERR_INVALID_ARG;
    out.* = sched.planNextStep() catch |err| return mapSchedErr(err);
    return QB_OK;
}

pub export fn qb_scheduler_commit_prefill(
    handle: ?*QbScheduler,
    request_id: u64,
    tokens_processed: u32,
    ssm_handle: u64,
) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    sched.commitPrefill(request_id, tokens_processed, ssm_handle) catch |err| return mapSchedErr(err);
    return QB_OK;
}

pub export fn qb_scheduler_commit_decode(
    handle: ?*QbScheduler,
    request_id: u64,
    accepted_tokens: ?[*]const i32,
    num_accepted: u32,
    hit_eos: bool,
    ssm_handle: u64,
    out_finished: ?*bool,
) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const toks: []const i32 = if (num_accepted == 0) &.{} else (accepted_tokens orelse return QB_ERR_INVALID_ARG)[0..num_accepted];
    const finished = sched.commitDecode(request_id, toks, hit_eos, ssm_handle) catch |err| return mapSchedErr(err);
    if (out_finished) |o| o.* = finished;
    return QB_OK;
}

pub export fn qb_scheduler_rollback(
    handle: ?*QbScheduler,
    request_id: u64,
    rejected_tokens: u32,
    out_rollback: ?*QbRollbackResult,
) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const res = sched.rollbackSpeculative(request_id, rejected_tokens) catch |err| return mapSchedErr(err);
    if (out_rollback) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_scheduler_record_step_ns(handle: ?*QbScheduler, step_kind: u8, elapsed_ns: u64) callconv(.c) void {
    const sched = asScheduler(handle) orelse return;
    const kind = decodeStepKind(step_kind) orelse return;
    sched.recordStepDuration(kind, elapsed_ns);
}

pub export fn qb_scheduler_cancel(handle: ?*QbScheduler, request_id: u64) callconv(.c) bool {
    const sched = asScheduler(handle) orelse return false;
    return sched.cancel(request_id);
}

pub export fn qb_scheduler_evict_cache(
    handle: ?*QbScheduler,
    want_bytes: u64,
    out_trim: ?*QbTrimResult,
) callconv(.c) i32 {
    const sched = asScheduler(handle) orelse return QB_ERR_INVALID_ARG;
    const res = sched.evictFromCache(want_bytes);
    if (out_trim) |o| o.* = res;
    return QB_OK;
}

pub export fn qb_scheduler_stats(handle: ?*const QbScheduler, out_stats: ?*QbSchedulerStats) callconv(.c) i32 {
    const sched = asSchedulerConst(handle) orelse return QB_ERR_INVALID_ARG;
    const out = out_stats orelse return QB_ERR_INVALID_ARG;
    out.* = sched.stats();
    return QB_OK;
}
