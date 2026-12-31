//! `quickcache.Ledger` — Single Host Owner of KV & Recurrent Cache Validity.
//!
//! Pure host state machine (zero GPU dependencies) borrowed by `KvPool`, `Scheduler`,
//! `RadixPrefixCache`, and C-ABI executors. Owns:
//! - `SeqHandle` (`slot: u32`, `generation: u32`, packed `u64`; retires at `maxInt(u32)`, never wraps)
//! - Declared `StateKinds` (`.attention_only` or `.hybrid`; no default, never inferred)
//! - Per-sequence committed `len`, `pending_len`, open leases in bind order, page list,
//!   token history `[0, len)`, and monotonic recurrent checkpoints (`RecurrentCheckpoint`)
//! - When the engine may free a copy of its recurrent state (`StateHandles`, `takeReleasedStates`)
//! - Unified restore position (`restorePoint`) shared across prefix attach and sequence rewind
//! - Per-page reference count (`refs`, `radix_refs`), GPU `pins`, lifecycle (`free`/`held`/`draining`),
//!   and committed full-page token records for verified prefix reuse
//! - Copy-on-write decisions when appending into a shared (`refs > 1`) page
//! - Execution leases (`LeaseToken` wrapping monotonic `LeaseId: u64`, never reused, idempotent
//!   completion, fault-quarantine via `abandonFaulted`) owning derived `block_tables`,
//!   `slot_mapping`, `seq_lens`, and `cow_copies`

const std = @import("std");
const builtin = @import("builtin");
const restore_point = @import("restore_point.zig");
const StateHandles = @import("state_handles.zig").StateHandles;

const Allocator = std.mem.Allocator;
pub const StateKinds = restore_point.StateKinds;
pub const RecurrentCheckpoint = restore_point.RecurrentCheckpoint;
pub const RestorePoint = restore_point.RestorePoint;

pub const LeaseId = u64;
pub const invalid_lease: LeaseId = 0;

/// Linear capability token returned by `Ledger.bind` ("the binder completes", `#225`).
/// `Ledger.complete` accepts only a `LeaseToken`; read-only inspection via `leaseView(token.id)`
/// takes the plain `LeaseId`.
pub const LeaseToken = struct {
    id: LeaseId,

    pub const invalid: LeaseToken = .{ .id = invalid_lease };

    pub inline fn isValid(self: LeaseToken) bool {
        return self.id != invalid_lease;
    }

    pub inline fn eql(a: LeaseToken, b: LeaseToken) bool {
        return a.id == b.id;
    }
};

pub const Error = error{
    InvalidConfig,
    InvalidArgument,
    StaleHandle,
    InvalidState,
    ActiveLease,
    InvalidLease,
    PoolExhausted,
    OutOfPages,
    InvalidRewind,
    DuplicateSequence,
    DuplicateStateHandle,
    SequenceTooLong,
    TokenMismatch,
    InvalidPage,
    WrongQueue,
    WrongThread,
    OutOfMemory,
};

/// Single sequence identity shared across ledger, engine, scheduler, and C ABIs.
/// `generation == 0` is always invalid; once a slot reaches `maxInt(u32)` and ends,
/// it is permanently retired rather than wrapped.
pub const SeqHandle = packed struct(u64) {
    slot: u32,
    generation: u32,

    pub const invalid: SeqHandle = .{ .slot = std.math.maxInt(u32), .generation = 0 };

    pub fn toU64(self: SeqHandle) u64 {
        return @bitCast(self);
    }

    pub fn fromU64(raw: u64) SeqHandle {
        return @bitCast(raw);
    }

    pub fn eql(a: SeqHandle, b: SeqHandle) bool {
        return a.toU64() == b.toU64();
    }

    pub fn isValid(self: SeqHandle) bool {
        return self.generation != 0;
    }
};

pub const SeqState = enum(u8) {
    free = 0,
    live = 1,
    failed = 2,
    ending = 3,
    retired = 4,
};

pub const PageState = enum(u8) {
    free = 0,
    held = 1,
    draining = 2,
};

pub const LeaseOutcome = enum(u8) {
    ok = 0,
    failed = 1,
    cancelled = 2,
};

pub const LedgerConfig = struct {
    max_slots: u32,
    num_pages: u32,
    page_size: u32,
    bytes_per_page: u64,
    /// Declared model state kinds (`.attention_only` or `.hybrid`; required, no default, #1023).
    state_kinds: StateKinds,
    /// Contiguous pool mode: each sequence holds at most one page (`page_size == capacity`).
    contiguous_mode: bool = false,
    /// Enforce single-owner thread access on every mutation (debug/safe check + `WrongThread` error).
    enforce_owner_thread: bool = true,
};

pub const BindItem = struct {
    seq: SeqHandle,
    append: u32 = 0,
    tokens: []const i32 = &.{},
};

pub const BindOptions = struct {
    /// Minimum `max_pages` width for `block_tables` (pads trailing columns with `-1`, used by replay).
    pad_max_pages: u32 = 0,
    /// Optional hard upper bound on per-sequence pages (refuses with `SequenceTooLong` if exceeded).
    max_pages_limit: ?u32 = null,
};

/// Read-only Phase-1 resource plan returned by `Ledger.planBind` (shared by `bind` and external planners).
pub const BindPlan = struct {
    /// Total fresh physical pages required (`tail_pages + cow_count`).
    new_pages: u32,
    /// Number of copy-on-write page splits required for shared mid-page writes.
    cow_count: u32,
    /// Total tokens appended across all items in the batch.
    total_appends: u32,
    /// Maximum logical page count across all items in the batch.
    max_pages: u32,
    /// Effective `block_tables` column width (`max(max_pages, opts.pad_max_pages)`).
    table_max_pages: u32,
    /// Upper bound on distinct pinned pages for this lease.
    max_pinned_bound: u32,
    /// True iff `new_pages <= free_pages` right now.
    fits_free_pages: bool,
};

pub const CowCopy = struct {
    src_page: u32,
    dst_page: u32,
    /// Number of leading valid tokens `[0, copy_tokens)` to copy on GPU before appending.
    copy_tokens: u32,
};

pub const LeaseSeqEntry = struct {
    seq: SeqHandle,
    start_pos: u32,
    append: u32,
    effective_len: u32,
    slot_mapping_offset: u32,
    num_pages: u32,
};

/// Read-only view into lease-owned dispatch tables and copy-on-write plan.
/// Valid until the lease completes via `Ledger.complete`.
pub const LeaseView = struct {
    id: LeaseId,
    max_pages: u32,
    entries: []const LeaseSeqEntry,
    /// Row-major `[entries.len, max_pages]` physical page IDs, padded with `-1`.
    block_tables: []const i32,
    /// Flat physical slot indices (`page_id * page_size + offset`) for all appended tokens in entry order.
    slot_mapping: []const i32,
    /// Per-sequence effective readable lengths `[entries.len]` (`start_pos + append`).
    seq_lens: []const i32,
    /// Copy-on-write GPU copies to encode before appending into any formerly shared page.
    cow_copies: []const CowCopy,
    /// Distinct physical pages pinned by this lease.
    pinned_pages: []const u32,
};

pub const RewindResult = struct {
    new_len: u32,
    rewound_tokens: u32,
    freed_pages: u32,
    /// Restored recurrent checkpoint handle valid at `new_len` (0 for `.attention_only` or position 0).
    recurrent_handle: u64 = 0,
};

pub const EndResult = struct {
    donated_pages: u32,
    donated_tokens: u32,
    /// True if the sequence transitioned directly to `free` (or `retired`);
    /// false if open leases keep it in `ending` until the last lease completes.
    finalized: bool,
};

pub const LedgerStats = extern struct {
    max_slots: u32 = 0,
    live_slots: u32 = 0,
    failed_slots: u32 = 0,
    ending_slots: u32 = 0,
    retired_slots: u32 = 0,
    num_pages: u32 = 0,
    free_pages: u32 = 0,
    draining_pages: u32 = 0,
    pinned_pages: u32 = 0,
    radix_pages: u32 = 0,
    active_leases: u32 = 0,
    page_size: u32 = 0,
    bytes_per_page: u64 = 0,
};

const PendingStatus = enum(u8) {
    open = 0,
    ok = 1,
    failed = 2,
    cancelled = 3,
};

const PendingCowUndo = struct {
    page_idx: u32,
    src_page: u32,
    dst_page: u32,
};

/// The tokens of an open append lie in the capacity of `SeqRecord.tokens`, behind the committed ones. A sequence has at
/// most one open append, and it starts at `len`.
const PendingLease = struct {
    lease_id: LeaseId,
    start_pos: u32,
    append: u32,
    old_page_count: u32,
    cow_undo: ?PendingCowUndo = null,
    status: PendingStatus = .open,
};

const SeqRecord = struct {
    slot: u32,
    generation: u32 = 1,
    state: SeqState = .free,
    /// Committed KV length (advances strictly in bind order on `.ok` lease completion).
    len: u32 = 0,
    /// Committed length plus all active open appends in bind order.
    pending_len: u32 = 0,
    /// Physical pages currently owned/referenced by this sequence (each holds 1 ref in `Ledger.pages`).
    pages: std.ArrayListUnmanaged(u32) = .empty,
    /// Committed token IDs for `[0, len)`. Invariant: `tokens.items.len == len`.
    tokens: std.ArrayListUnmanaged(i32) = .empty,
    /// Open leases touching this sequence, in strict bind order.
    open_leases: std.ArrayListUnmanaged(PendingLease) = .empty,
    /// Monotonic recurrent (SSM/GDN) checkpoints recorded for hybrid sequences.
    recurrent_checkpoints: std.ArrayListUnmanaged(RecurrentCheckpoint) = .empty,
    /// Latest recurrent state handle valid for this sequence (0 when attention-only or none).
    recurrent_handle: u64 = 0,

    fn deinit(self: *SeqRecord, allocator: Allocator) void {
        self.open_leases.deinit(allocator);
        self.pages.deinit(allocator);
        self.tokens.deinit(allocator);
        self.recurrent_checkpoints.deinit(allocator);
    }
};

const PageRecord = struct {
    state: PageState = .free,
    refs: u32 = 0,
    radix_refs: u32 = 0,
    pins: u32 = 0,
    /// Exact ledger tokens for a full committed page (`len == page_size`), kept while `refs > 0`.
    committed_tokens: ?[]i32 = null,
};

/// The tables of one lease. They belong to it alone while it is open, and `Ledger.spare_leases` keeps them for a later
/// `bind` after that.
const LeaseRecord = struct {
    id: LeaseId = invalid_lease,
    max_pages: u32 = 0,
    entries: std.ArrayListUnmanaged(LeaseSeqEntry) = .empty,
    block_tables: std.ArrayListUnmanaged(i32) = .empty,
    slot_mapping: std.ArrayListUnmanaged(i32) = .empty,
    seq_lens: std.ArrayListUnmanaged(i32) = .empty,
    cow_copies: std.ArrayListUnmanaged(CowCopy) = .empty,
    pinned_pages: std.ArrayListUnmanaged(u32) = .empty,

    fn deinit(self: *LeaseRecord, allocator: Allocator) void {
        self.entries.deinit(allocator);
        self.block_tables.deinit(allocator);
        self.slot_mapping.deinit(allocator);
        self.seq_lens.deinit(allocator);
        self.cow_copies.deinit(allocator);
        self.pinned_pages.deinit(allocator);
    }

    /// After the lease: a view that somebody still reads shows no plausible values in a debug build.
    fn forget(self: *LeaseRecord) void {
        self.id = invalid_lease;
        @memset(self.entries.items, undefined);
        @memset(self.block_tables.items, undefined);
        @memset(self.slot_mapping.items, undefined);
        @memset(self.seq_lens.items, undefined);
        @memset(self.cow_copies.items, undefined);
        @memset(self.pinned_pages.items, undefined);
    }
};

/// Gives `list` the length `n`. The values are not set.
fn setLen(comptime T: type, list: *std.ArrayListUnmanaged(T), allocator: Allocator, n: usize) Error![]T {
    list.clearRetainingCapacity();
    list.ensureTotalCapacity(allocator, n) catch return Error.OutOfMemory;
    list.items.len = n;
    return list.items;
}

const AtomicSnapshot = struct {
    live_slots: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    failed_slots: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    ending_slots: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    retired_slots: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    free_pages: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    draining_pages: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    pinned_pages: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    radix_pages: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    active_leases: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

fn ceilDiv(a: u32, b: u32) u32 {
    if (a == 0) return 0;
    return (a - 1) / b + 1;
}

pub const Ledger = struct {
    allocator: Allocator,
    cfg: LedgerConfig,
    /// Current owner thread (`null` only during an explicit owner-initiated handoff).
    owner_thread: ?std.Thread.Id,
    queue_bound: bool = false,
    bound_queue_id: u64 = 0,
    pool_bound: bool = false,
    bound_pool_id: u64 = 0,
    /// A scheduler uses this ledger. It protects an old waiting request only from its own newcomers, so a second one
    /// could take the memory again and again.
    has_scheduler: bool = false,
    closed: bool = false,
    faulted: bool = false,

    slots: []SeqRecord,
    free_slots: []u32,
    free_slot_top: usize,

    pages: []PageRecord,
    free_pages: []u32,
    free_page_top: usize,

    next_lease_id: LeaseId = 1,
    active_leases: std.ArrayListUnmanaged(LeaseRecord) = .empty,
    /// Tables of leases that are complete. There is always room for the ones of all open leases, so `complete` cannot fail.
    spare_leases: std.ArrayListUnmanaged(LeaseRecord) = .empty,
    /// Only for `bind`: which items need a copy of their last page.
    needs_cow: std.ArrayListUnmanaged(bool) = .empty,

    /// The handles in all `recurrent_checkpoints`, and in the prefix cache that points here.
    state_handles: StateHandles = .{},

    // Maintained counters for O(1) stats & atomic snapshots.
    live_slots: u32 = 0,
    failed_slots: u32 = 0,
    ending_slots: u32 = 0,
    retired_slots: u32 = 0,
    draining_pages: u32 = 0,
    pinned_pages: u32 = 0,
    radix_pages: u32 = 0,
    atomic_stats: AtomicSnapshot = .{},

    pub fn init(allocator: Allocator, cfg: LedgerConfig) Error!Ledger {
        if (!cfg.state_kinds.isValid() or
            cfg.max_slots == 0 or cfg.num_pages == 0 or cfg.page_size == 0 or cfg.bytes_per_page == 0)
        {
            return Error.InvalidConfig;
        }
        if (cfg.num_pages > std.math.maxInt(i32) or cfg.page_size > std.math.maxInt(i32)) {
            return Error.InvalidConfig;
        }
        const total_slots = std.math.mul(u64, cfg.num_pages, cfg.page_size) catch return Error.InvalidConfig;
        if (total_slots > std.math.maxInt(i32)) return Error.InvalidConfig;
        _ = std.math.mul(u64, cfg.num_pages, cfg.bytes_per_page) catch return Error.InvalidConfig;

        const slots = allocator.alloc(SeqRecord, cfg.max_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(slots);
        const free_slots = allocator.alloc(u32, cfg.max_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(free_slots);
        const pages = allocator.alloc(PageRecord, cfg.num_pages) catch return Error.OutOfMemory;
        errdefer allocator.free(pages);
        const free_pages = allocator.alloc(u32, cfg.num_pages) catch return Error.OutOfMemory;

        for (0..cfg.max_slots) |i| {
            slots[i] = .{ .slot = @intCast(i) };
            free_slots[i] = @intCast(cfg.max_slots - 1 - i);
        }
        for (0..cfg.num_pages) |i| {
            pages[i] = .{};
            free_pages[i] = @intCast(cfg.num_pages - 1 - i);
        }

        var self: Ledger = .{
            .allocator = allocator,
            .cfg = cfg,
            .owner_thread = std.Thread.getCurrentId(),
            .slots = slots,
            .free_slots = free_slots,
            .free_slot_top = cfg.max_slots,
            .pages = pages,
            .free_pages = free_pages,
            .free_page_top = cfg.num_pages,
        };
        self.publishAtomicStats();
        return self;
    }

    pub fn deinit(self: *Ledger) void {
        std.debug.assert(self.active_leases.items.len == 0);
        for (self.active_leases.items) |*l| l.deinit(self.allocator);
        self.active_leases.deinit(self.allocator);
        for (self.spare_leases.items) |*l| l.deinit(self.allocator);
        self.spare_leases.deinit(self.allocator);
        self.needs_cow.deinit(self.allocator);
        self.state_handles.deinit(self.allocator);
        for (self.slots) |*s| s.deinit(self.allocator);
        for (self.pages) |*p| {
            if (p.committed_tokens) |toks| self.allocator.free(toks);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.free_slots);
        self.allocator.free(self.pages);
        self.allocator.free(self.free_pages);
    }

    pub fn config(self: *const Ledger) LedgerConfig {
        return self.cfg;
    }

    /// True once `abandonFaulted()` has quarantined this ledger after an unproven GPU fault.
    pub fn isFaulted(self: *const Ledger) bool {
        return self.faulted;
    }

    /// Check owner-thread discipline on mutating operations (T01).
    pub fn checkOwnerThread(self: *const Ledger) Error!void {
        if (!self.cfg.enforce_owner_thread) return;
        const owner = self.owner_thread orelse return Error.WrongThread;
        if (std.Thread.getCurrentId() != owner) return Error.WrongThread;
    }

    /// Release ownership from the current owner thread so a dedicated worker thread can claim it
    /// via `claimOwnerThread()`. Callable ONLY by the current owner while zero leases are active.
    pub fn releaseOwnerForHandoff(self: *Ledger) Error!void {
        try self.checkOwnerThread();
        if (self.active_leases.items.len != 0) return Error.ActiveLease;
        self.owner_thread = null;
    }

    /// Claim ownership on a target worker thread after the previous owner called
    /// `releaseOwnerForHandoff()`. Refuses with `WrongThread` if the ledger already has an owner.
    /// Concurrency requirement: the caller MUST establish a happens-before ordering between
    /// `releaseOwnerForHandoff()` on the old owner thread and `claimOwnerThread()` on the new
    /// owner thread (for example via thread spawn, join, channel, or mutex/atomic handoff).
    pub fn claimOwnerThread(self: *Ledger) Error!void {
        if (self.owner_thread != null) return Error.WrongThread;
        if (self.active_leases.items.len != 0) return Error.ActiveLease;
        self.owner_thread = std.Thread.getCurrentId();
    }

    /// Bind this ledger to a single GPU queue (`queue_id != 0`, S11 / review finding 3).
    /// Idempotent for the same `queue_id`; refuses a different queue.
    /// Note: the first successful `bind(queue_id, ...)` also binds the ledger to `queue_id` automatically.
    pub fn bindQueue(self: *Ledger, queue_id: u64) Error!void {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        if (queue_id == 0) return Error.InvalidArgument;
        if (self.queue_bound and self.bound_queue_id != queue_id) return Error.WrongQueue;
        self.queue_bound = true;
        self.bound_queue_id = queue_id;
    }

    /// Pure read-only pre-check before a `KvPool` allocates GPU buffers (`#409` K11).
    /// Verifies owner thread, open/non-faulted ledger state, queue compatibility, and that no
    /// `KvPool` has ever been bound to this ledger (live or after a prior pool's `deinit`).
    /// `pool_bytes_per_page` is the size of one page in the pool. Another value in this ledger's config would make every
    /// memory number of the scheduler and the prefix cache wrong, so it is refused with `InvalidConfig` (#1869).
    pub fn checkBindPool(self: *const Ledger, queue_id: u64, pool_bytes_per_page: u64) Error!void {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        if (queue_id == 0) return Error.InvalidArgument;
        if (self.queue_bound and self.bound_queue_id != queue_id) return Error.WrongQueue;
        if (self.pool_bound) return Error.InvalidState;
        if (self.cfg.bytes_per_page != pool_bytes_per_page) return Error.InvalidConfig;
    }

    /// Permanently bind this ledger to a single GPU `KvPool` (`pool_id != 0`, `#409` K11).
    /// Because committed page bytes live exclusively in that backing `KvPool`, once bound no
    /// second `KvPool` (live or after `pool1.deinit()`) may attach to this ledger.
    /// Atomically validates and binds both queue affinity and pool identity.
    pub fn bindPool(self: *Ledger, queue_id: u64, pool_id: u64) Error!void {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        if (queue_id == 0 or pool_id == 0) return Error.InvalidArgument;
        if (self.queue_bound and self.bound_queue_id != queue_id) return Error.WrongQueue;
        if (self.pool_bound) {
            if (self.bound_pool_id != pool_id) return Error.InvalidState;
            return;
        }
        self.queue_bound = true;
        self.bound_queue_id = queue_id;
        self.pool_bound = true;
        self.bound_pool_id = pool_id;
    }

    /// Close the ledger. Refuses while any lease is still active (P08).
    pub fn close(self: *Ledger) Error!void {
        try self.checkOwnerThread();
        if (self.active_leases.items.len != 0) return Error.ActiveLease;
        self.closed = true;
    }

    /// Quarantine the ledger after an unproven GPU fault (e.g. `CMD_STATUS_NOT_TERMINAL`):
    /// - Marks `self.faulted = true` so subsequent `open`/`bind`/`planBind`/`rewind`/
    ///   `attachPrefix`/`bindQueue`/radix-retain calls fail closed with `Error.InvalidState`.
    /// - Transitions every live sequence in any active lease to `.failed` (and finalizes any
    ///   `.ending` sequence whose open leases are cleared), frees the lease dispatch tables,
    ///   and clears `active_leases` WITHOUT decrementing `page.pins`
    ///   or returning pinned pages to `free_pages`.
    /// - Idempotent once faulted; allows subsequent `end(..., 0, null)`, `releaseRadixPage`,
    ///   `complete(previously_issued_token, ...)`, `close()`, and `deinit()` to succeed cleanly.
    pub fn abandonFaulted(self: *Ledger) Error!void {
        try self.checkOwnerThread();
        if (self.faulted) return;
        self.faulted = true;

        for (self.active_leases.items) |*lease| {
            for (lease.entries.items) |entry| {
                const seq = &self.slots[entry.seq.slot];
                if (seq.generation != entry.seq.generation) continue;
                seq.open_leases.clearRetainingCapacity();
                seq.pending_len = seq.len;
                if (seq.state == .live) {
                    self.transitionLiveToFailed(seq);
                } else if (seq.state == .ending) {
                    self.finalizeEndingSeq(seq);
                }
            }
            lease.deinit(self.allocator);
        }
        self.active_leases.clearRetainingCapacity();
        self.publishAtomicStats();
    }

    /// Open a new sequence (`free -> live`).
    pub fn open(self: *Ledger) Error!SeqHandle {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        if (self.free_slot_top == 0) return Error.PoolExhausted;

        const slot_idx = self.free_slots[self.free_slot_top - 1];
        const seq = &self.slots[slot_idx];
        std.debug.assert(seq.state == .free and seq.generation != 0);
        self.free_slot_top -= 1;

        seq.state = .live;
        seq.len = 0;
        seq.pending_len = 0;
        seq.pages.clearRetainingCapacity();
        seq.tokens.clearRetainingCapacity();
        std.debug.assert(seq.open_leases.items.len == 0);
        self.live_slots += 1;
        self.publishAtomicStats();

        return .{ .slot = slot_idx, .generation = seq.generation };
    }

    /// Pure read-only Phase-1 validator and resource planner shared by `bind` and external schedulers.
    /// Allocates nothing and mutates nothing. Accepts empty `item.tokens` for dry-run planning or
    /// `item.tokens.len == item.append`; returns `fits_free_pages = false` instead of `OutOfPages`.
    /// When `out_needs_cow` is provided (`len >= items.len`), populates each item's copy-on-write
    /// decision so `bind` never recomputes it.
    pub fn planBind(
        self: *const Ledger,
        items: []const BindItem,
        opts: BindOptions,
        out_needs_cow: ?[]bool,
    ) Error!BindPlan {
        if (self.closed or self.faulted) return Error.InvalidState;
        if (items.len == 0 or items.len > std.math.maxInt(i32)) return Error.InvalidArgument;
        if (out_needs_cow) |dst| {
            if (dst.len < items.len) return Error.InvalidArgument;
        }

        const ps = self.cfg.page_size;
        var total_new_pages: u64 = 0;
        var total_cow: u64 = 0;
        var total_appends: u64 = 0;
        var batch_max_pages: u32 = 0;
        var max_pinned_bound: u64 = 0;

        for (items, 0..) |item, i| {
            const seq = try self.resolveLiveSeqConst(item.seq);
            for (0..i) |prev| {
                if (items[prev].seq.eql(item.seq)) return Error.DuplicateSequence;
            }
            // Area 6 ruling (Rev 2.8 §4.2): refuse a writing bind on a sequence while that
            // sequence has any non-terminal tail lease (open or submitted), for any holder.
            if (item.append > 0 and seq.open_leases.items.len > 0) return Error.ActiveLease;
            if (item.tokens.len != 0 and item.tokens.len != item.append) return Error.InvalidArgument;

            const start_pos: u32 = seq.pending_len;
            const end_pos_u64 = std.math.add(u64, start_pos, item.append) catch return Error.SequenceTooLong;
            if (end_pos_u64 > std.math.maxInt(i32)) return Error.SequenceTooLong;
            const end_pos: u32 = @intCast(end_pos_u64);

            if (self.cfg.contiguous_mode and end_pos > ps) return Error.SequenceTooLong;

            const needed_pages: u32 = ceilDiv(end_pos, ps);
            if (opts.max_pages_limit) |limit| {
                if (needed_pages > limit) return Error.SequenceTooLong;
            }
            const old_pages: u32 = @intCast(seq.pages.items.len);
            std.debug.assert(needed_pages >= old_pages);

            var cow_for_item: u32 = 0;
            if (item.append > 0 and (start_pos % ps) != 0) {
                const boundary_idx: usize = start_pos / ps;
                std.debug.assert(boundary_idx < seq.pages.items.len);
                const boundary_pid = seq.pages.items[boundary_idx];
                if (self.pages[boundary_pid].refs > 1) {
                    cow_for_item = 1;
                }
            }
            if (out_needs_cow) |dst| dst[i] = (cow_for_item != 0);

            total_cow += cow_for_item;
            total_new_pages += cow_for_item + (needed_pages - old_pages);
            total_appends = std.math.add(u64, total_appends, item.append) catch return Error.SequenceTooLong;
            if (total_appends > std.math.maxInt(i32)) return Error.SequenceTooLong;
            if (needed_pages > batch_max_pages) batch_max_pages = needed_pages;
            max_pinned_bound += @as(u64, needed_pages) + cow_for_item;
        }

        const table_max_pages: u32 = @max(batch_max_pages, opts.pad_max_pages);
        const bt_elems = std.math.mul(usize, items.len, table_max_pages) catch return Error.InvalidArgument;
        if (bt_elems > std.math.maxInt(i32)) return Error.InvalidArgument;
        if (total_new_pages > std.math.maxInt(u32) or total_cow > std.math.maxInt(u32) or max_pinned_bound > std.math.maxInt(u32)) {
            return Error.SequenceTooLong;
        }

        return .{
            .new_pages = @intCast(total_new_pages),
            .cow_count = @intCast(total_cow),
            .total_appends = @intCast(total_appends),
            .max_pages = batch_max_pages,
            .table_max_pages = table_max_pages,
            .max_pinned_bound = @intCast(max_pinned_bound),
            .fits_free_pages = total_new_pages <= self.free_page_top,
        };
    }

    /// Phase-1 all-or-nothing lease bind: validates handles and queue (`queue_id != 0`; auto-binds
    /// to `queue_id` on the first successful bind and refuses any different queue afterwards),
    /// computes copy-on-write decisions via `planBind`, takes required pages and lease-owned
    /// tables, and pins every referenced page. Any error leaves the state of the ledger unchanged.
    /// The tables come from an earlier lease, so a step that is not larger than one before allocates nothing.
    pub fn bind(
        self: *Ledger,
        queue_id: u64,
        items: []const BindItem,
        opts: BindOptions,
    ) Error!LeaseToken {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        if (queue_id == 0) return Error.InvalidArgument;
        if (self.queue_bound and self.bound_queue_id != queue_id) return Error.WrongQueue;
        if (self.next_lease_id == std.math.maxInt(LeaseId)) return Error.InvalidLease;
        if (items.len == 0 or items.len > std.math.maxInt(i32)) return Error.InvalidArgument;

        // ── Step A: Pure read-only validation and resource budgeting (zero mutations) ──
        const needs_cow = try setLen(bool, &self.needs_cow, self.allocator, items.len);

        const plan = try self.planBind(items, opts, needs_cow);
        for (items) |item| {
            if (item.tokens.len != item.append) return Error.InvalidArgument;
        }
        if (!plan.fits_free_pages) return Error.OutOfPages;

        const ps = self.cfg.page_size;
        const total_cow: usize = plan.cow_count;
        const total_appends: usize = plan.total_appends;
        const table_max_pages: u32 = plan.table_max_pages;
        const bt_elems: usize = items.len * @as(usize, table_max_pages);
        const max_pinned_bound: usize = plan.max_pinned_bound;

        // ── Step B: Reserve ALL lease tables & sequence capacities (zero state mutations) ──
        // Until step C the lease stays in the spare list, so an error has nothing to give back.
        const spares = @max(self.spare_leases.items.len, 1);
        self.spare_leases.ensureTotalCapacity(self.allocator, self.active_leases.items.len + spares) catch return Error.OutOfMemory;
        if (self.spare_leases.items.len == 0) self.spare_leases.appendAssumeCapacity(.{});
        const lease = &self.spare_leases.items[self.spare_leases.items.len - 1];
        const entries = try setLen(LeaseSeqEntry, &lease.entries, self.allocator, items.len);
        const block_tables = try setLen(i32, &lease.block_tables, self.allocator, bt_elems);
        const slot_mapping = try setLen(i32, &lease.slot_mapping, self.allocator, total_appends);
        const seq_lens = try setLen(i32, &lease.seq_lens, self.allocator, items.len);
        const cow_copies = try setLen(CowCopy, &lease.cow_copies, self.allocator, total_cow);
        const pinned_scratch = try setLen(u32, &lease.pinned_pages, self.allocator, max_pinned_bound);

        for (items) |item| {
            const seq = &self.slots[item.seq.slot];
            const start_pos: u32 = seq.pending_len;
            const end_pos: u32 = start_pos + item.append;
            const needed_pages: u32 = ceilDiv(end_pos, ps);
            seq.pages.ensureTotalCapacity(self.allocator, needed_pages) catch return Error.OutOfMemory;
            seq.tokens.ensureTotalCapacity(self.allocator, end_pos) catch return Error.OutOfMemory;
            seq.open_leases.ensureTotalCapacity(self.allocator, seq.open_leases.items.len + 1) catch return Error.OutOfMemory;
        }
        self.active_leases.ensureTotalCapacity(self.allocator, self.active_leases.items.len + 1) catch return Error.OutOfMemory;

        // ── Step C: Infallible state commit ──
        @memset(block_tables, -1);
        const lease_id = self.next_lease_id;
        var cow_cursor: usize = 0;
        var slot_cursor: u32 = 0;
        var pinned_len: usize = 0;

        for (items, 0..) |item, i| {
            const seq = &self.slots[item.seq.slot];
            const start_pos: u32 = seq.pending_len;
            const end_pos: u32 = start_pos + item.append;
            const old_pages: u32 = @intCast(seq.pages.items.len);
            const needed_pages: u32 = ceilDiv(end_pos, ps);

            var cow_undo: ?PendingCowUndo = null;
            if (item.append > 0 and (start_pos % ps) != 0) {
                const boundary_idx: u32 = start_pos / ps;
                const src_pid = seq.pages.items[boundary_idx];
                if (needs_cow[i]) {
                    const dst_pid = self.popFreePageAssumeAvailable();
                    self.pages[dst_pid] = .{ .state = .held, .refs = 1, .radix_refs = 0, .pins = 0, .committed_tokens = null };
                    // Pin src before dropping seq's ref so src stays alive (held/draining) during GPU COW copy.
                    pinned_len = self.pinPageUnique(src_pid, pinned_scratch, pinned_len);
                    self.decrementPageRef(src_pid);
                    seq.pages.items[boundary_idx] = dst_pid;
                    cow_copies[cow_cursor] = .{
                        .src_page = src_pid,
                        .dst_page = dst_pid,
                        .copy_tokens = start_pos % ps,
                    };
                    cow_cursor += 1;
                    cow_undo = .{ .page_idx = boundary_idx, .src_page = src_pid, .dst_page = dst_pid };
                } else {
                    // Private partial page being extended: clear any stale committed-token flag.
                    if (self.pages[src_pid].committed_tokens) |toks| {
                        self.allocator.free(toks);
                        self.pages[src_pid].committed_tokens = null;
                    }
                }
            }

            var p_idx: u32 = old_pages;
            while (p_idx < needed_pages) : (p_idx += 1) {
                const pid = self.popFreePageAssumeAvailable();
                self.pages[pid] = .{ .state = .held, .refs = 1, .radix_refs = 0, .pins = 0, .committed_tokens = null };
                seq.pages.appendAssumeCapacity(pid);
            }

            for (seq.pages.items[0..needed_pages], 0..) |pid, col| {
                block_tables[i * table_max_pages + col] = @intCast(pid);
                pinned_len = self.pinPageUnique(pid, pinned_scratch, pinned_len);
            }

            const map_off = slot_cursor;
            for (0..item.append) |t| {
                const pos: u32 = start_pos + @as(u32, @intCast(t));
                const pid = seq.pages.items[pos / ps];
                const phys_slot: u32 = pid * ps + (pos % ps);
                slot_mapping[slot_cursor] = @intCast(phys_slot);
                slot_cursor += 1;
            }

            seq_lens[i] = @intCast(end_pos);
            entries[i] = .{
                .seq = item.seq,
                .start_pos = start_pos,
                .append = item.append,
                .effective_len = end_pos,
                .slot_mapping_offset = map_off,
                .num_pages = needed_pages,
            };
            if (item.append > 0) {
                std.debug.assert(start_pos == seq.tokens.items.len);
                @memcpy(seq.tokens.unusedCapacitySlice()[0..item.append], item.tokens);
            }
            seq.open_leases.appendAssumeCapacity(.{
                .lease_id = lease_id,
                .start_pos = start_pos,
                .append = item.append,
                .old_page_count = old_pages,
                .cow_undo = cow_undo,
                .status = .open,
            });
            seq.pending_len = end_pos;
        }
        std.debug.assert(cow_cursor == total_cow);
        lease.id = lease_id;
        lease.max_pages = table_max_pages;
        lease.pinned_pages.shrinkRetainingCapacity(pinned_len);
        self.active_leases.appendAssumeCapacity(self.spare_leases.pop().?);
        // Lock ledger to `queue_id` on the first successful bind (infallible commit).
        self.queue_bound = true;
        self.bound_queue_id = queue_id;
        self.next_lease_id += 1;
        self.publishAtomicStats();
        return .{ .id = lease_id };
    }

    /// Borrow read-only dispatch tables and COW plan for an active lease.
    pub fn leaseView(self: *const Ledger, lease_id: LeaseId) ?LeaseView {
        for (self.active_leases.items) |*l| {
            if (l.id == lease_id) {
                return .{
                    .id = l.id,
                    .max_pages = l.max_pages,
                    .entries = l.entries.items,
                    .block_tables = l.block_tables.items,
                    .slot_mapping = l.slot_mapping.items,
                    .seq_lens = l.seq_lens.items,
                    .cow_copies = l.cow_copies.items,
                    .pinned_pages = l.pinned_pages.items,
                };
            }
        }
        return null;
    }

    /// Complete a lease using the `LeaseToken` returned by `bind`. Idempotent per issued
    /// token (re-completing an already completed token, or completing a previously issued token
    /// after `abandonFaulted()`, is a no-op).
    /// Advances each sequence's committed `len` strictly over a contiguous run of `.ok`
    /// completions in bind order (D02). Any writing lease that completes `.failed` transitions
    /// the sequence to `.failed` so subsequent leases add nothing to `len`.
    pub fn complete(self: *Ledger, token: LeaseToken, outcome: LeaseOutcome) Error!void {
        try self.checkOwnerThread();
        const lease_id = token.id;
        if (lease_id == invalid_lease or lease_id >= self.next_lease_id) return Error.InvalidLease;
        if (self.faulted) return; // Faulted ledger: active leases were abandoned; issued tokens are idempotent no-ops.

        var found_idx: ?usize = null;
        for (self.active_leases.items, 0..) |*l, idx| {
            if (l.id == lease_id) {
                found_idx = idx;
                break;
            }
        }
        const lease_idx = found_idx orelse return; // Already completed: idempotent no-op.
        var lease = self.active_leases.orderedRemove(lease_idx);
        defer {
            lease.forget();
            self.spare_leases.appendAssumeCapacity(lease);
        }

        // Process sequence-side lease completions BEFORE dropping pins so unsubmitted
        // COW cancellations can restore `src_page` while it is still guaranteed pinned.
        for (lease.entries.items) |entry| {
            const seq = &self.slots[entry.seq.slot];
            // Locate this lease in seq.open_leases.
            var p_idx: ?usize = null;
            for (seq.open_leases.items, 0..) |p, idx| {
                if (p.lease_id == lease_id) {
                    p_idx = idx;
                    break;
                }
            }
            if (p_idx) |idx| {
                const is_tail = (idx + 1 == seq.open_leases.items.len);
                if (outcome == .cancelled and is_tail and seq.state == .live) {
                    // Clean rollback of an unsubmitted trailing step: restore COW & release tail pages.
                    const pend = seq.open_leases.pop().?;
                    while (seq.pages.items.len > pend.old_page_count) {
                        const tail_pid = seq.pages.pop().?;
                        self.decrementPageRef(tail_pid);
                    }
                    if (pend.cow_undo) |undo| {
                        std.debug.assert(seq.pages.items[undo.page_idx] == undo.dst_page);
                        self.incrementPageRef(undo.src_page);
                        seq.pages.items[undo.page_idx] = undo.src_page;
                        self.decrementPageRef(undo.dst_page);
                    }
                    seq.pending_len = pend.start_pos;
                } else {
                    seq.open_leases.items[idx].status = switch (outcome) {
                        .ok => .ok,
                        .failed => .failed,
                        .cancelled => .cancelled,
                    };
                    if (entry.append > 0 and outcome != .ok and seq.state == .live) {
                        self.transitionLiveToFailed(seq);
                    }
                }
                self.drainSeqHead(seq);
                if (seq.state == .ending and seq.open_leases.items.len == 0) {
                    self.finalizeEndingSeq(seq);
                }
            }
        }

        // Release every pin held by this lease; draining pages with pins == 0 return to free_pages.
        for (lease.pinned_pages.items) |pid| {
            self.unpinPage(pid);
        }
        self.publishAtomicStats();
    }

    /// Record (or update) a recurrent (SSM/GDN) checkpoint at committed `token_pos` (`<= seq.len`)
    /// for a `.hybrid` ledger. Refused with `InvalidConfig` on `.attention_only` ledgers, and with
    /// `DuplicateStateHandle` if the ledger still knows the handle from another place.
    pub fn recordRecurrentCheckpoint(
        self: *Ledger,
        handle: SeqHandle,
        token_pos: u32,
        state_handle: u64,
    ) Error!void {
        try self.prepareRecurrentCheckpoint(handle, token_pos, state_handle);
        const seq = try self.resolveLiveSeq(handle);
        if (token_pos > seq.len) return Error.InvalidArgument;

        var i: usize = seq.recurrent_checkpoints.items.len;
        while (i > 0 and seq.recurrent_checkpoints.items[i - 1].token_pos > token_pos) i -= 1;
        if (i > 0 and seq.recurrent_checkpoints.items[i - 1].token_pos == token_pos) {
            const checkpoint = &seq.recurrent_checkpoints.items[i - 1];
            const old = checkpoint.state_handle;
            if (old == state_handle) return;
            self.state_handles.keep(state_handle);
            checkpoint.state_handle = state_handle;
            self.state_handles.drop(old);
        } else {
            self.state_handles.keep(state_handle);
            seq.recurrent_checkpoints.insertAssumeCapacity(i, .{ .token_pos = token_pos, .state_handle = state_handle });
        }
        seq.recurrent_handle = seq.recurrent_checkpoints.items[seq.recurrent_checkpoints.items.len - 1].state_handle;
    }

    /// All that can refuse a `recordRecurrentCheckpoint` at `token_pos`, except a position after the end. After a
    /// success, that call cannot fail. So a caller that first adds the tokens can ask before it changes anything.
    pub fn prepareRecurrentCheckpoint(
        self: *Ledger,
        handle: SeqHandle,
        token_pos: u32,
        state_handle: u64,
    ) Error!void {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        if (!self.cfg.state_kinds.hasRecurrent()) return Error.InvalidConfig;
        if (state_handle == 0) return Error.InvalidArgument;
        const seq = try self.resolveLiveSeq(handle);
        if (seq.open_leases.items.len != 0) return Error.ActiveLease;
        if (self.state_handles.isKnown(state_handle)) {
            for (seq.recurrent_checkpoints.items) |cp| {
                if (cp.token_pos == token_pos and cp.state_handle == state_handle) return;
            }
            return Error.DuplicateStateHandle;
        }
        self.state_handles.reserve(self.allocator) catch return Error.OutOfMemory;
        seq.recurrent_checkpoints.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
    }

    /// Gives back state handles that no sequence and no cache entry keeps any more, and returns how many. Each one
    /// comes out once. After `abandonFaulted` none comes out: nobody knows when the GPU stops using the copies.
    pub fn takeReleasedStates(self: *Ledger, out: []u64) Error!usize {
        try self.checkOwnerThread();
        if (self.faulted) return 0;
        return self.state_handles.take(out);
    }

    /// Shrink-only rewind of a live sequence (also serves speculative reject and restore, S05).
    /// Delegates final restored position to `restore_point.restorePoint` so hybrid KV length and
    /// recurrent checkpoint position always land on the same token offset.
    /// Refuses while any open lease exists on the sequence.
    pub fn rewind(self: *Ledger, handle: SeqHandle, target_len: u32) Error!RewindResult {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        const seq = try self.resolveLiveSeq(handle);
        if (seq.open_leases.items.len != 0) return Error.ActiveLease;
        if (target_len > seq.len) return Error.InvalidRewind;

        const rp = restore_point.restorePoint(
            self.cfg.state_kinds,
            target_len,
            seq.recurrent_checkpoints.items,
        );
        const restored_len = rp.token_pos;

        const old_len = seq.len;
        const needed_pages = ceilDiv(restored_len, self.cfg.page_size);
        var freed_pages: u32 = 0;
        while (seq.pages.items.len > needed_pages) {
            const pid = seq.pages.pop().?;
            const was_free = self.free_page_top;
            self.decrementPageRef(pid);
            if (self.free_page_top > was_free) freed_pages += 1;
        }
        if (needed_pages > 0 and (restored_len % self.cfg.page_size) != 0) {
            const tail_pid = seq.pages.items[needed_pages - 1];
            if (self.pages[tail_pid].refs == 1) {
                if (self.pages[tail_pid].committed_tokens) |toks| {
                    self.allocator.free(toks);
                    self.pages[tail_pid].committed_tokens = null;
                }
            }
        }
        seq.len = restored_len;
        seq.pending_len = restored_len;
        seq.tokens.shrinkRetainingCapacity(restored_len);

        while (seq.recurrent_checkpoints.items.len > 0 and
            seq.recurrent_checkpoints.items[seq.recurrent_checkpoints.items.len - 1].token_pos > restored_len)
        {
            self.state_handles.drop(seq.recurrent_checkpoints.pop().?.state_handle);
        }
        seq.recurrent_handle = rp.recurrent_handle;
        self.publishAtomicStats();

        return .{
            .new_len = restored_len,
            .rewound_tokens = old_len - restored_len,
            .freed_pages = freed_pages,
            .recurrent_handle = rp.recurrent_handle,
        };
    }

    /// Attach full committed pages to a fresh sequence (`len == 0`, no open leases) using the
    /// single `restore_point.restorePoint` owner.
    /// - Compares EVERY position's `request_tokens` against the ledger's committed tokens for each
    ///   candidate page and stops at the first mismatch (E07).
    /// - For `.attention_only`: refuses any non-zero `checkpoint` with `InvalidConfig` and attaches
    ///   all token-verified pages.
    /// - For `.hybrid`: clamps the attached prefix to `checkpoint.token_pos` (or `0` when no
    ///   checkpoint is supplied), refusing non-page-aligned checkpoints with `InvalidArgument`, and
    ///   records the restored checkpoint on the sequence so KV and recurrent state always agree.
    pub fn attachPrefixWithCheckpoint(
        self: *Ledger,
        handle: SeqHandle,
        page_ids: []const u32,
        request_tokens: []const i32,
        checkpoint: ?RecurrentCheckpoint,
    ) Error!RestorePoint {
        return self.attachAtLeast(handle, page_ids, request_tokens, checkpoint, 0);
    }

    /// Like `attachPrefixWithCheckpoint`, but attaches all of `request_tokens` or changes nothing (`TokenMismatch`).
    pub fn attachWholePrefix(
        self: *Ledger,
        handle: SeqHandle,
        page_ids: []const u32,
        request_tokens: []const i32,
        checkpoint: ?RecurrentCheckpoint,
    ) Error!RestorePoint {
        return self.attachAtLeast(handle, page_ids, request_tokens, checkpoint, request_tokens.len);
    }

    fn attachAtLeast(
        self: *Ledger,
        handle: SeqHandle,
        page_ids: []const u32,
        request_tokens: []const i32,
        checkpoint: ?RecurrentCheckpoint,
        min_tokens: usize,
    ) Error!RestorePoint {
        const nothing: Error!RestorePoint = if (min_tokens > 0) Error.TokenMismatch else RestorePoint{};
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        if (!self.cfg.state_kinds.hasRecurrent()) {
            if (checkpoint) |cp| {
                if (cp.state_handle != 0) return Error.InvalidConfig;
            }
        }
        const seq = try self.resolveLiveSeq(handle);
        if (seq.open_leases.items.len != 0) return Error.ActiveLease;
        if (seq.len != 0 or seq.pages.items.len != 0) return Error.InvalidState;

        const ps = self.cfg.page_size;
        const max_candidate_pages = @min(page_ids.len, request_tokens.len / ps);
        if (self.cfg.contiguous_mode and max_candidate_pages > 1) return Error.SequenceTooLong;
        if (max_candidate_pages == 0) return nothing;

        // Validate candidate pages and find longest token-verified prefix before mutating anything.
        var match_pages: usize = 0;
        for (page_ids[0..max_candidate_pages], 0..) |pid, i| {
            if (pid >= self.cfg.num_pages) return Error.InvalidPage;
            const page = &self.pages[pid];
            if (page.state != .held or page.refs == 0) return Error.InvalidPage;
            const ledger_toks = page.committed_tokens orelse return Error.InvalidPage;
            if (ledger_toks.len != ps) return Error.InvalidPage;
            // Disallow aliasing the same physical page twice in one sequence.
            for (0..i) |prev| {
                if (page_ids[prev] == pid) return Error.InvalidPage;
            }
            const req_slice = request_tokens[i * ps .. (i + 1) * ps];
            if (!std.mem.eql(i32, ledger_toks, req_slice)) break;
            match_pages = i + 1;
        }
        if (match_pages == 0) return nothing;

        const verified_tokens_u64 = std.math.mul(u64, match_pages, ps) catch return Error.SequenceTooLong;
        if (verified_tokens_u64 > std.math.maxInt(i32)) return Error.SequenceTooLong;
        const verified_tokens: u32 = @intCast(verified_tokens_u64);

        const cp_buf = [_]RecurrentCheckpoint{checkpoint orelse .{ .token_pos = 0, .state_handle = 0 }};
        const cps: []const RecurrentCheckpoint = if (checkpoint != null) &cp_buf else &.{};
        const rp = restore_point.restorePoint(self.cfg.state_kinds, verified_tokens, cps);
        if (rp.token_pos == 0) return nothing;
        if ((rp.token_pos % ps) != 0) return Error.InvalidArgument;
        if (rp.token_pos < min_tokens) return Error.TokenMismatch;

        const attach_pages: usize = rp.token_pos / ps;
        seq.pages.ensureTotalCapacity(self.allocator, attach_pages) catch return Error.OutOfMemory;
        seq.tokens.ensureTotalCapacity(self.allocator, rp.token_pos) catch return Error.OutOfMemory;
        if (rp.recurrent_handle != 0) {
            seq.recurrent_checkpoints.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
            self.state_handles.reserve(self.allocator) catch return Error.OutOfMemory;
        }

        for (page_ids[0..attach_pages]) |pid| {
            self.incrementPageRef(pid);
            seq.pages.appendAssumeCapacity(pid);
            seq.tokens.appendSliceAssumeCapacity(self.pages[pid].committed_tokens.?);
        }
        seq.len = rp.token_pos;
        seq.pending_len = rp.token_pos;
        if (rp.recurrent_handle != 0) {
            seq.recurrent_checkpoints.appendAssumeCapacity(.{
                .token_pos = rp.token_pos,
                .state_handle = rp.recurrent_handle,
            });
            self.state_handles.keep(rp.recurrent_handle);
            seq.recurrent_handle = rp.recurrent_handle;
        }
        self.publishAtomicStats();
        return rp;
    }

    /// Attach full committed pages to a fresh sequence without a recurrent checkpoint.
    /// Delegates to `attachPrefixWithCheckpoint(..., null)` (returns `0` on `.hybrid` ledgers).
    pub fn attachPrefix(
        self: *Ledger,
        handle: SeqHandle,
        page_ids: []const u32,
        request_tokens: []const i32,
    ) Error!u32 {
        const rp = try self.attachPrefixWithCheckpoint(handle, page_ids, request_tokens, null);
        return rp.token_pos;
    }

    /// Retain radix references on full committed pages under `min(max_tokens, seq.len)` for a live
    /// sequence with no open leases (B03, B11). Writes retained page IDs into `out_pages` and returns count.
    pub fn retainCommittedPages(
        self: *Ledger,
        handle: SeqHandle,
        max_tokens: u32,
        out_pages: []u32,
    ) Error!u32 {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        const seq = try self.resolveLiveSeq(handle);
        if (seq.open_leases.items.len != 0) return Error.ActiveLease;
        const n = try self.donateFullPagesInternal(seq, max_tokens, out_pages);
        self.publishAtomicStats();
        return n;
    }

    /// Retain an additional radix reference on an already committed, held page (B11).
    pub fn retainRadixPage(self: *Ledger, page_id: u32) Error!void {
        try self.checkOwnerThread();
        if (self.closed or self.faulted) return Error.InvalidState;
        if (page_id >= self.cfg.num_pages) return Error.InvalidPage;
        const p = &self.pages[page_id];
        if (p.state != .held or p.refs == 0 or p.committed_tokens == null) return Error.InvalidPage;
        p.refs += 1;
        if (p.radix_refs == 0) self.radix_pages += 1;
        p.radix_refs += 1;
        self.publishAtomicStats();
    }

    /// Release one radix reference on `page_id` (B11). If `refs == 0` and `pins > 0`, the page
    /// enters `.draining` until the in-flight lease completes; otherwise it returns to `free_pages`.
    pub fn releaseRadixPage(self: *Ledger, page_id: u32) Error!void {
        try self.checkOwnerThread();
        if (page_id >= self.cfg.num_pages) return Error.InvalidPage;
        const p = &self.pages[page_id];
        if (p.radix_refs == 0 or p.refs == 0) return Error.InvalidPage;
        p.radix_refs -= 1;
        if (p.radix_refs == 0) self.radix_pages -= 1;
        self.decrementPageRef(page_id);
        self.publishAtomicStats();
    }

    /// End a sequence (`live, failed -> ending`, and `ending -> free`/`retired` once its last open
    /// lease completes, bumping generation).
    /// When `keep_len > 0`: donates full committed pages under `min(keep_len, len)` as radix-referenced
    /// pages into `out_donated_pages` (requires `.live`, zero open leases, and non-null `out_donated_pages`).
    /// When `keep_len == 0`: also valid while open leases are in flight (B07 cancel mid-step); pages
    /// transition to `.draining` until the in-flight leases complete.
    pub fn end(
        self: *Ledger,
        handle: SeqHandle,
        keep_len: u32,
        out_donated_pages: ?[]u32,
    ) Error!EndResult {
        try self.checkOwnerThread();
        const seq = try self.resolveLiveOrFailedSeq(handle);

        var donated_pages: u32 = 0;
        if (keep_len > 0) {
            if (self.faulted or seq.state != .live) return Error.InvalidState;
            if (seq.open_leases.items.len != 0) return Error.ActiveLease;
            const dst = out_donated_pages orelse return Error.InvalidArgument;
            donated_pages = try self.donateFullPagesInternal(seq, keep_len, dst);
        }

        // Transition live/failed -> ending.
        if (seq.state == .live) {
            self.live_slots -= 1;
        } else {
            self.failed_slots -= 1;
        }
        seq.state = .ending;
        self.ending_slots += 1;

        // Release sequence page refs immediately; any pinned page enters `.draining` until completion.
        while (seq.pages.items.len > 0) {
            const pid = seq.pages.pop().?;
            self.decrementPageRef(pid);
        }

        const finalized = seq.open_leases.items.len == 0;
        if (finalized) {
            self.finalizeEndingSeq(seq);
        }
        self.publishAtomicStats();

        return .{
            .donated_pages = donated_pages,
            .donated_tokens = donated_pages * self.cfg.page_size,
            .finalized = finalized,
        };
    }

    // ── Read-Only Inspection ─────────────────────────────────────────────────

    pub fn seqState(self: *const Ledger, handle: SeqHandle) Error!SeqState {
        const seq = try self.resolveAnyHandle(handle);
        return seq.state;
    }

    pub fn seqLen(self: *const Ledger, handle: SeqHandle) Error!u32 {
        const seq = try self.resolveAnyHandle(handle);
        return seq.len;
    }

    pub fn seqPendingLen(self: *const Ledger, handle: SeqHandle) Error!u32 {
        const seq = try self.resolveAnyHandle(handle);
        return seq.pending_len;
    }

    pub fn seqOpenLeaseCount(self: *const Ledger, handle: SeqHandle) Error!u32 {
        const seq = try self.resolveAnyHandle(handle);
        return @intCast(seq.open_leases.items.len);
    }

    /// Borrow committed token IDs for `[0, len)`.
    /// Invalidated by any subsequent mutating call (`bind`, `complete`, `rewind`, `attachPrefix`, `end`).
    pub fn seqTokens(self: *const Ledger, handle: SeqHandle) Error![]const i32 {
        const seq = try self.resolveAnyHandle(handle);
        return seq.tokens.items;
    }

    /// Borrow the sequence's current physical page list.
    /// Invalidated by any subsequent mutating call (`bind`, `complete`, `rewind`, `attachPrefix`, `end`).
    pub fn seqPages(self: *const Ledger, handle: SeqHandle) Error![]const u32 {
        const seq = try self.resolveAnyHandle(handle);
        return seq.pages.items;
    }

    pub fn seqRecurrentHandle(self: *const Ledger, handle: SeqHandle) Error!u64 {
        const seq = try self.resolveAnyHandle(handle);
        return seq.recurrent_handle;
    }

    pub fn seqRecurrentHandleAt(self: *const Ledger, handle: SeqHandle, token_pos: u32) Error!u64 {
        const seq = try self.resolveAnyHandle(handle);
        for (seq.recurrent_checkpoints.items) |cp| {
            if (cp.token_pos == token_pos) return cp.state_handle;
        }
        return 0;
    }

    pub fn seqRecurrentCheckpoints(self: *const Ledger, handle: SeqHandle) Error![]const RecurrentCheckpoint {
        const seq = try self.resolveAnyHandle(handle);
        return seq.recurrent_checkpoints.items;
    }

    pub fn pageState(self: *const Ledger, page_id: u32) Error!PageState {
        if (page_id >= self.cfg.num_pages) return Error.InvalidPage;
        return self.pages[page_id].state;
    }

    pub fn pageRefs(self: *const Ledger, page_id: u32) Error!u32 {
        if (page_id >= self.cfg.num_pages) return Error.InvalidPage;
        return self.pages[page_id].refs;
    }

    pub fn pageRadixRefs(self: *const Ledger, page_id: u32) Error!u32 {
        if (page_id >= self.cfg.num_pages) return Error.InvalidPage;
        return self.pages[page_id].radix_refs;
    }

    pub fn pagePins(self: *const Ledger, page_id: u32) Error!u32 {
        if (page_id >= self.cfg.num_pages) return Error.InvalidPage;
        return self.pages[page_id].pins;
    }

    pub fn pageCommittedTokens(self: *const Ledger, page_id: u32) ?[]const i32 {
        if (page_id >= self.cfg.num_pages) return null;
        return self.pages[page_id].committed_tokens;
    }

    pub fn activeLeaseCount(self: *const Ledger) u32 {
        return @intCast(self.active_leases.items.len);
    }

    pub fn stats(self: *const Ledger) LedgerStats {
        return .{
            .max_slots = self.cfg.max_slots,
            .live_slots = self.live_slots,
            .failed_slots = self.failed_slots,
            .ending_slots = self.ending_slots,
            .retired_slots = self.retired_slots,
            .num_pages = self.cfg.num_pages,
            .free_pages = @intCast(self.free_page_top),
            .draining_pages = self.draining_pages,
            .pinned_pages = self.pinned_pages,
            .radix_pages = self.radix_pages,
            .active_leases = @intCast(self.active_leases.items.len),
            .page_size = self.cfg.page_size,
            .bytes_per_page = self.cfg.bytes_per_page,
        };
    }

    /// Lock-free atomic snapshot safe to call from ANY thread (T01).
    pub fn statsAtomic(self: *const Ledger) LedgerStats {
        return .{
            .max_slots = self.cfg.max_slots,
            .live_slots = self.atomic_stats.live_slots.load(.acquire),
            .failed_slots = self.atomic_stats.failed_slots.load(.acquire),
            .ending_slots = self.atomic_stats.ending_slots.load(.acquire),
            .retired_slots = self.atomic_stats.retired_slots.load(.acquire),
            .num_pages = self.cfg.num_pages,
            .free_pages = self.atomic_stats.free_pages.load(.acquire),
            .draining_pages = self.atomic_stats.draining_pages.load(.acquire),
            .pinned_pages = self.atomic_stats.pinned_pages.load(.acquire),
            .radix_pages = self.atomic_stats.radix_pages.load(.acquire),
            .active_leases = self.atomic_stats.active_leases.load(.acquire),
            .page_size = self.cfg.page_size,
            .bytes_per_page = self.cfg.bytes_per_page,
        };
    }

    /// Test-only helper to exercise generation retirement at `maxInt(u32)` without 2^32 cycles.
    pub fn setSlotGenerationForTest(self: *Ledger, handle: SeqHandle, generation: u32) Error!SeqHandle {
        if (!builtin.is_test) @compileError("setSlotGenerationForTest is only available in tests");
        if (generation == 0) return Error.InvalidArgument;
        const seq = try self.resolveLiveSeq(handle);
        if (seq.open_leases.items.len != 0) return Error.ActiveLease;
        seq.generation = generation;
        return .{ .slot = seq.slot, .generation = generation };
    }

    /// Test-only helper to exercise lease-id exhaustion (`maxInt(u64)`) without 2^64 binds.
    pub fn setNextLeaseIdForTest(self: *Ledger, next_id: LeaseId) Error!void {
        if (!builtin.is_test) @compileError("setNextLeaseIdForTest is only available in tests");
        if (next_id == invalid_lease) return Error.InvalidArgument;
        try self.checkOwnerThread();
        self.next_lease_id = next_id;
    }

    // ── Internal Helpers ─────────────────────────────────────────────────────

    fn resolveAnyHandle(self: *const Ledger, handle: SeqHandle) Error!*const SeqRecord {
        if (!handle.isValid() or handle.slot >= self.cfg.max_slots) return Error.StaleHandle;
        const seq = &self.slots[handle.slot];
        if (seq.generation != handle.generation) return Error.StaleHandle;
        if (seq.state == .free or seq.state == .retired) return Error.StaleHandle;
        return seq;
    }

    fn resolveLiveSeqConst(self: *const Ledger, handle: SeqHandle) Error!*const SeqRecord {
        if (!handle.isValid() or handle.slot >= self.cfg.max_slots) return Error.StaleHandle;
        const seq = &self.slots[handle.slot];
        if (seq.generation != handle.generation) return Error.StaleHandle;
        return switch (seq.state) {
            .live => seq,
            .free, .retired => Error.StaleHandle,
            .failed, .ending => Error.InvalidState,
        };
    }

    fn resolveLiveSeq(self: *Ledger, handle: SeqHandle) Error!*SeqRecord {
        if (!handle.isValid() or handle.slot >= self.cfg.max_slots) return Error.StaleHandle;
        const seq = &self.slots[handle.slot];
        if (seq.generation != handle.generation) return Error.StaleHandle;
        return switch (seq.state) {
            .live => seq,
            .free, .retired => Error.StaleHandle,
            .failed, .ending => Error.InvalidState,
        };
    }

    fn resolveLiveOrFailedSeq(self: *Ledger, handle: SeqHandle) Error!*SeqRecord {
        if (!handle.isValid() or handle.slot >= self.cfg.max_slots) return Error.StaleHandle;
        const seq = &self.slots[handle.slot];
        if (seq.generation != handle.generation) return Error.StaleHandle;
        return switch (seq.state) {
            .live, .failed => seq,
            .free, .retired => Error.StaleHandle,
            .ending => Error.InvalidState,
        };
    }

    fn donateFullPagesInternal(self: *Ledger, seq: *const SeqRecord, keep_len: u32, out_pages: []u32) Error!u32 {
        const ps = self.cfg.page_size;
        const usable = @min(keep_len, seq.len);
        const full_pages = @min(usable / ps, @as(u32, @intCast(out_pages.len)));
        if (full_pages == 0) return 0;

        // Phase 1: allocate any missing committed_tokens slices upfront (all-or-nothing on OOM).
        const staged = self.allocator.alloc(?[]i32, full_pages) catch return Error.OutOfMemory;
        var staged_count: usize = 0;
        errdefer {
            for (0..staged_count) |k| {
                if (staged[k]) |toks| self.allocator.free(toks);
            }
            self.allocator.free(staged);
        }
        for (0..full_pages) |i| {
            const pid = seq.pages.items[i];
            const tok_slice = seq.tokens.items[i * ps .. (i + 1) * ps];
            if (self.pages[pid].committed_tokens) |existing| {
                std.debug.assert(std.mem.eql(i32, existing, tok_slice));
                staged[i] = null;
            } else {
                staged[i] = self.allocator.dupe(i32, tok_slice) catch return Error.OutOfMemory;
            }
            staged_count = i + 1;
        }

        // Phase 2: install newly duplicated token slices and retain radix refs (infallible).
        for (0..full_pages) |i| {
            const pid = seq.pages.items[i];
            const p = &self.pages[pid];
            if (staged[i]) |toks| p.committed_tokens = toks;
            p.refs += 1;
            if (p.radix_refs == 0) self.radix_pages += 1;
            p.radix_refs += 1;
            out_pages[i] = pid;
        }
        self.allocator.free(staged);
        return full_pages;
    }

    fn popFreePageAssumeAvailable(self: *Ledger) u32 {
        std.debug.assert(self.free_page_top > 0);
        self.free_page_top -= 1;
        const pid = self.free_pages[self.free_page_top];
        std.debug.assert(self.pages[pid].state == .free and self.pages[pid].refs == 0 and self.pages[pid].pins == 0);
        return pid;
    }

    fn pinPageUnique(self: *Ledger, pid: u32, pinned_buf: []u32, pinned_len: usize) usize {
        for (pinned_buf[0..pinned_len]) |existing| {
            if (existing == pid) return pinned_len;
        }
        pinned_buf[pinned_len] = pid;
        const p = &self.pages[pid];
        if (p.pins == 0) self.pinned_pages += 1;
        p.pins += 1;
        return pinned_len + 1;
    }

    fn unpinPage(self: *Ledger, pid: u32) void {
        const p = &self.pages[pid];
        std.debug.assert(p.pins > 0);
        p.pins -= 1;
        if (p.pins == 0) {
            self.pinned_pages -= 1;
            if (p.refs == 0 and p.state == .draining) {
                self.draining_pages -= 1;
                self.recyclePageToFree(pid);
            }
        }
    }

    fn incrementPageRef(self: *Ledger, pid: u32) void {
        const p = &self.pages[pid];
        std.debug.assert(p.state == .held or p.state == .draining);
        if (p.state == .draining) {
            self.draining_pages -= 1;
            p.state = .held;
        }
        p.refs += 1;
    }

    fn decrementPageRef(self: *Ledger, pid: u32) void {
        const p = &self.pages[pid];
        std.debug.assert(p.refs > 0);
        p.refs -= 1;
        if (p.refs == 0) {
            if (p.pins > 0) {
                if (p.state != .draining) {
                    p.state = .draining;
                    self.draining_pages += 1;
                }
            } else {
                self.recyclePageToFree(pid);
            }
        }
    }

    fn recyclePageToFree(self: *Ledger, pid: u32) void {
        const p = &self.pages[pid];
        std.debug.assert(p.refs == 0 and p.radix_refs == 0 and p.pins == 0);
        if (p.committed_tokens) |toks| {
            self.allocator.free(toks);
            p.committed_tokens = null;
        }
        p.state = .free;
        std.debug.assert(self.free_page_top < self.cfg.num_pages);
        self.free_pages[self.free_page_top] = pid;
        self.free_page_top += 1;
    }

    fn transitionLiveToFailed(self: *Ledger, seq: *SeqRecord) void {
        std.debug.assert(seq.state == .live);
        self.live_slots -= 1;
        seq.state = .failed;
        self.failed_slots += 1;
    }

    fn drainSeqHead(_: *Ledger, seq: *SeqRecord) void {
        while (seq.open_leases.items.len > 0 and seq.open_leases.items[0].status != .open) {
            const head = seq.open_leases.orderedRemove(0);
            if (head.status == .ok and seq.state == .live) {
                seq.len += head.append;
                seq.tokens.items.len += head.append;
                std.debug.assert(seq.tokens.items.len == seq.len);
            }
        }
    }

    fn finalizeEndingSeq(self: *Ledger, seq: *SeqRecord) void {
        std.debug.assert(seq.state == .ending and seq.open_leases.items.len == 0 and seq.pages.items.len == 0);
        self.ending_slots -= 1;
        seq.len = 0;
        seq.pending_len = 0;
        seq.tokens.clearRetainingCapacity();
        for (seq.recurrent_checkpoints.items) |cp| self.state_handles.drop(cp.state_handle);
        seq.recurrent_checkpoints.clearRetainingCapacity();
        seq.recurrent_handle = 0;

        if (seq.generation == std.math.maxInt(u32)) {
            seq.state = .retired;
            self.retired_slots += 1;
        } else {
            seq.generation += 1;
            seq.state = .free;
            self.free_slots[self.free_slot_top] = seq.slot;
            self.free_slot_top += 1;
        }
    }

    fn publishAtomicStats(self: *Ledger) void {
        self.atomic_stats.live_slots.store(self.live_slots, .release);
        self.atomic_stats.failed_slots.store(self.failed_slots, .release);
        self.atomic_stats.ending_slots.store(self.ending_slots, .release);
        self.atomic_stats.retired_slots.store(self.retired_slots, .release);
        self.atomic_stats.free_pages.store(@intCast(self.free_page_top), .release);
        self.atomic_stats.draining_pages.store(self.draining_pages, .release);
        self.atomic_stats.pinned_pages.store(self.pinned_pages, .release);
        self.atomic_stats.radix_pages.store(self.radix_pages, .release);
        self.atomic_stats.active_leases.store(@intCast(self.active_leases.items.len), .release);
    }
};
