// SPDX-License-Identifier: Apache-2.0

//! `Scheduler` — Continuous Batching, Memory Admission & Chunked Prefill-Interleave Planner.
//!
//! Integrates `RadixPrefixCache` and `SlotPool` into a deterministic, zero-stub serving scheduler:
//! - One answer to "does it fit" (`fit`), crediting ONLY provably `reclaimable` cache bytes (never pinned
//!   residency or the prompt's own matched prefix).
//! - One order of requests (`goesBefore`) for slots and for prompt parts: a long wait, then short prompts, then
//!   priority (`background` / `normal` / `high`), then arrival.
//! - Exclusive single-flight admission without head-of-line blocking + memory-hold drain guard.
//! - Chunked prefill budgeting with deterministic count- and wall-time-weighted decode interleaving
//!   (`decode_share_bps`) plus chunk-boundary preemption for small / high-priority prompts.
//! - Generation-tagged slot handles (`qslifecycle.Handle`) carried in `StepItem.slot_handle` and
//!   checked on every `commitPrefill` / `commitDecode` / `rollbackSpeculative` call so stale or
//!   reused slots are always refused with `Error.StaleHandle` (#406).
//! - Per-holder radix pin handles (`Slot.prefix_pin`) so prefix unpinning on teardown/re-pinning
//!   never double-unpins a shared ancestor (#388, #389).
//! - Zero-allocation `StepPlan` output for any number of requests (`.idle` | `.prefill_chunk` | `.decode_batch`).

const std = @import("std");
const lifecycle = @import("qslifecycle");
const quickcache = @import("quickcache");
const quickplan = @import("quickplan");
const restore_point = quickcache.restore_point;
const radix_mod = quickcache.radix_cache;
const slot_mod = @import("slot_pool.zig");

const Allocator = std.mem.Allocator;

pub const Handle = lifecycle.Handle;
pub const StateKinds = restore_point.StateKinds;
pub const RadixPrefixCache = radix_mod.RadixPrefixCache;
pub const SlotPool = slot_mod.SlotPool;
pub const Slot = slot_mod.Slot;
pub const SlotPhase = slot_mod.SlotPhase;
pub const RollbackResult = slot_mod.RollbackResult;

/// The largest `max_batch_size`: what the slot index can name. Memory is meant to be the limit, so size no array with it.
pub const MAX_BATCH_SIZE: usize = slot_mod.INVALID_POS - 1;
pub const MAX_DECODE_SHARE_BPS: u16 = 9000; // 90% max decode share (mirrors PREFILL_DECODE_SHARE_MAX)

pub const SUBMIT_FLAG_EXCLUSIVE: u8 = 1 << 0;
pub const SUBMIT_FLAG_SKIP_PREFIX_CACHE: u8 = 1 << 1;
pub const SUBMIT_FLAG_SPECULATIVE: u8 = 1 << 2;

pub const STEP_ITEM_FLAG_PREFIX_RESTORED: u8 = 1 << 0;
pub const STEP_ITEM_FLAG_LAST_PREFILL_CHUNK: u8 = 1 << 1;
pub const STEP_ITEM_FLAG_SPECULATIVE: u8 = 1 << 2;

pub const Error = error{
    InvalidConfig,
    InvalidRequest,
    DuplicateRequestId,
    RequestNotFound,
    StaleHandle,
    InvalidPhase,
    RefusedMemory,
    OutOfKvPages,
    WrongThread,
    ActiveLease,
    DuplicateStateHandle,
    LedgerHasScheduler,
    OutOfMemory,
};

fn fromSlotErr(err: slot_mod.Error) Error {
    return switch (err) {
        error.StaleHandle => Error.StaleHandle,
        error.InvalidConfig => Error.InvalidConfig,
        error.OutOfKvPages => Error.OutOfKvPages,
        error.WrongThread => Error.WrongThread,
        error.ActiveLease => Error.ActiveLease,
        error.DuplicateStateHandle => Error.DuplicateStateHandle,
        error.OutOfMemory => Error.OutOfMemory,
        else => Error.InvalidPhase,
    };
}

pub const Priority = enum(u8) {
    background = 0,
    normal = 1,
    high = 2,
};

pub const StepKind = enum(u8) {
    idle = 0,
    prefill_chunk = 1,
    decode_batch = 2,
};

pub const AdmissionVerdict = enum(i32) {
    admit = 0,
    evict_and_admit = 1,
    hold_for_memory = 2,
    refuse = 3,
};

/// Memory admission bill (pinned C ABI layout).
///
/// Proven invariant (`admit.zig` / `abi/engine.zig`):
/// - `evictable`: total resident cache bytes (pinned + unpinned).
/// - `reclaimable`: bytes provably freeable right now (excluding pinned nodes AND any unpinned
///   prefix that this prompt itself will match and pin upon restore).
///
/// Only `Scheduler.fit` decides from it. It credits ONLY `reclaimable`, NEVER `evictable`.
pub const Bill = extern struct {
    needed: u64 = 0,
    available: u64 = 0,
    evictable: u64 = 0,
    reclaimable: u64 = 0,
    chunk: u64 = 0,
};

/// The value of `SchedulerConfig.memory_budget_bytes` for "no budget": only the page pool limits the memory.
pub const MEMORY_BUDGET_NOT_SET: u64 = std.math.maxInt(u64);

pub const SchedulerConfig = extern struct {
    max_batch_size: u16 = 64,
    max_draft_tokens: u16 = 8,
    /// Speculative decoding is enabled when active decode batch `<= batch_spec_max_slots`.
    batch_spec_max_slots: u16 = 1,
    /// Decode wall-time share in basis points (0..9000, default 2500 = 25%).
    decode_share_bps: u16 = 2500,
    total_kv_pages: u32 = 4096,
    page_size: u32 = 16,
    max_prefill_chunk_tokens: u32 = 2048,
    /// The smallest prefill chunk while other slots decode. The others are multiples of it, except the largest one and
    /// one with the short rest of a prompt. Without a measured step, and with `interleave_max_pause_ms = 0`, it is the
    /// only size. It wins over `interleave_max_pause_ms`: an engine that needs a firm limit sets it smaller.
    interleave_prefill_chunk_tokens: u32 = 1024,
    /// Minimum decode batch rounds owed after each prefill chunk when decoders exist.
    interleave_decode_rounds: u32 = 1,
    /// Upper bound on consecutive interleaved decode rounds between prefill chunks. `init` refuses a larger
    /// `interleave_decode_rounds`.
    max_interleave_decode_rounds: u32 = 8,
    /// Small-tail boundary admission threshold (tokens).
    boundary_max_tail: u32 = 1024,
    /// High-priority boundary admission threshold (tokens).
    priority_max_tail: u32 = 8192,
    /// Physical bytes per KV page (required; 0 is rejected by `Scheduler.init`, #306 P60).
    bytes_per_page: u64,
    /// Cap on KV + transient memory. The pool size (`total_kv_pages * bytes_per_page`) is always a cap too (#306 M37).
    /// 0 means that nothing is left, so every request is refused (#1857).
    memory_budget_bytes: u64 = MEMORY_BUDGET_NOT_SET,
    /// Optional soft cap on radix prefix cache residency (0 = share `memory_budget_bytes`).
    radix_max_bytes: u64 = 0,
    /// Declared model state kinds (required; no default; `.attention_only` or `.hybrid`, #1023).
    state_kinds: StateKinds,
    /// Pinned C ABI version (populated by `qb_scheduler_config_default` and checked once in `c_abi.zig`).
    abi_version: u32 = 0,
    /// How long a prefill chunk should stop the slots that decode: near the first value if many decode and few prompts
    /// are in work, near the second one if many prompts are in work and few decode.
    interleave_min_pause_ms: u32 = 150,
    interleave_max_pause_ms: u32 = 1000,

    /// Narrow `memory_budget_bytes` to what the weights and the scratch memory leave (`quickplan.budgetAfter`, `#1028`).
    /// `total_budget_bytes` is `Open.memory_budget`, so 0 is "no total budget" and changes nothing. Never widens.
    pub fn withPostWeightBudget(
        self: SchedulerConfig,
        total_budget_bytes: u64,
        weight_bytes: u64,
        fixed_scratch_bytes: u64,
    ) SchedulerConfig {
        const budget = quickplan.budgetFromOpen(total_budget_bytes);
        var next = self;
        if (quickplan.budgetAfter(budget, weight_bytes, fixed_scratch_bytes)) |left| {
            next.memory_budget_bytes = @min(self.memory_budget_bytes, left);
        }
        return next;
    }
};

pub const SubmitRequest = struct {
    request_id: u64,
    prompt_tokens: []const i32,
    max_new_tokens: u32,
    priority: Priority = .normal,
    exclusive: bool = false,
    skip_prefix_cache: bool = false,
    speculative_enabled: bool = false,
    transient_extra_bytes: u64 = 0,
};

pub const StepItem = extern struct {
    request_id: u64 = 0,
    slot_handle: Handle = Handle.invalid,
    priority: u8 = 1,
    flags: u8 = 0,
    _pad0: u16 = 0,
    token_offset: u32 = 0,
    token_count: u32 = 0,
    draft_width: u16 = 0,
    _pad1: u16 = 0,
    cache_restore_offset: u32 = 0,
    kv_len: u32 = 0,
    ssm_checkpoint_handle: u64 = 0,
};

/// One step. `items` belong to the scheduler and are valid until the plan after the next one, or its `deinit`. So an
/// engine can plan and submit the next step before it hands out the tokens of this one.
pub const StepPlan = extern struct {
    kind: u8 = @backingInt(StepKind.idle),
    _pad0: [3]u8 = .{ 0, 0, 0 },
    step_id: u32 = 0,
    item_count: u32 = 0,
    total_tokens: u32 = 0,
    evicted_pages: u32 = 0,
    _pad1: u32 = 0,
    evicted_bytes: u64 = 0,
    items: [*]const StepItem = &no_items,

    const no_items: [0]StepItem = .{};

    pub fn stepKind(self: *const StepPlan) StepKind {
        return switch (self.kind) {
            1 => .prefill_chunk,
            2 => .decode_batch,
            else => .idle,
        };
    }

    pub fn slice(self: *const StepPlan) []const StepItem {
        return self.items[0..self.item_count];
    }
};

pub const SchedulerStats = extern struct {
    pending_count: u32 = 0,
    active_slots: u32 = 0,
    prefilling_slots: u32 = 0,
    decoding_slots: u32 = 0,
    free_pages: u32 = 0,
    cached_pages: u32 = 0,
    total_steps: u64 = 0,
    live_reserved_bytes: u64 = 0,
    evictable_cache_bytes: u64 = 0,
    reclaimable_cache_bytes: u64 = 0,
    available_memory_bytes: u64 = 0,
};

const PendingRequest = struct {
    request_id: u64,
    prompt_tokens: []i32,
    max_new_tokens: u32,
    priority: Priority,
    flags: u8,
    transient_extra_bytes: u64,
    arrival: u64,
    waiting_since_step: u64,
    held_since_step: ?u64 = null,
};

pub const Scheduler = struct {
    allocator: Allocator,
    cfg: SchedulerConfig,
    /// Shared authoritative host KV/recurrent ledger (`#409` Step 3, `#225`).
    ledger: *quickcache.Ledger,
    owns_ledger: bool,
    slot_pool: SlotPool,
    radix_cache: RadixPrefixCache,
    /// The items of the last two plans, used in turn, and the slots in the order of the plan. One place for each slot.
    plan_items: [2][]StepItem,
    plan_turn: u1 = 0,
    plan_order: []Handle,
    /// How many requests may run now: the slots whose memory the engine has (`setReadyPlaces`).
    ready_places: u32,

    pending: std.ArrayListUnmanaged(PendingRequest) = .empty,
    /// Maps active `request_id -> slot_handle` in O(1).
    active_map: std.AutoHashMapUnmanaged(u64, Handle) = .empty,

    // Memory & fairness state.
    live_reserved_bytes: u64 = 0,
    step_counter: u64 = 0,
    next_arrival: u64 = 0,
    starvation_age_steps: u64 = 32,
    held_drain_steps: u64 = 16,

    // Prefill-decode interleave state.
    owed_decode_rounds: u32 = 0,
    interleave_decode_streak: u32 = 0,
    decode_budget_ns: u64 = 0,
    decode_spent_ns: u64 = 0,
    last_decode_step_ns: u64 = 0,
    /// The measured time and tokens of the prefill steps. Each new step halves the weight of those before. Both are
    /// sums, so a short rest of a prompt, which is slow per token, counts little.
    prompt_ns: u64 = 0,
    prompt_tokens: u64 = 0,

    pub fn init(allocator: Allocator, cfg: SchedulerConfig) Error!Scheduler {
        try validateConfig(cfg); // before anything is allocated
        const owned_ledger = allocator.create(quickcache.Ledger) catch return Error.OutOfMemory;
        errdefer allocator.destroy(owned_ledger);

        owned_ledger.* = quickcache.Ledger.init(allocator, .{
            .max_slots = cfg.max_batch_size,
            .num_pages = cfg.total_kv_pages,
            .page_size = cfg.page_size,
            .bytes_per_page = cfg.bytes_per_page,
            .state_kinds = cfg.state_kinds,
        }) catch |err| return switch (err) {
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidConfig,
        };
        errdefer owned_ledger.deinit();

        var sched = try initWithLedger(allocator, cfg, owned_ledger);
        sched.owns_ledger = true;
        sched.slot_pool.allow_host_commit = true;
        return sched;
    }

    fn validateConfig(cfg: SchedulerConfig) Error!void {
        if (!cfg.state_kinds.isValid() or
            cfg.max_batch_size == 0 or cfg.max_batch_size > MAX_BATCH_SIZE or
            cfg.total_kv_pages == 0 or cfg.page_size == 0 or
            cfg.max_prefill_chunk_tokens == 0 or cfg.interleave_prefill_chunk_tokens == 0 or
            cfg.interleave_decode_rounds > cfg.max_interleave_decode_rounds or
            cfg.interleave_min_pause_ms > cfg.interleave_max_pause_ms or
            cfg.bytes_per_page == 0 or cfg.decode_share_bps > MAX_DECODE_SHARE_BPS)
        {
            return Error.InvalidConfig;
        }
    }

    /// Initialize a `Scheduler` sharing an externally owned `*quickcache.Ledger` (`#409` Step 3).
    /// Refuses configuration drift against `ledger.config()` (`InvalidConfig`), wrong-thread
    /// calls (`WrongThread`) and a ledger that another scheduler uses (`LedgerHasScheduler`).
    pub fn initWithLedger(allocator: Allocator, cfg: SchedulerConfig, ledger: *quickcache.Ledger) Error!Scheduler {
        try validateConfig(cfg);
        ledger.checkOwnerThread() catch return Error.WrongThread;
        if (ledger.has_scheduler) return Error.LedgerHasScheduler;

        var slot_pool = SlotPool.initWithLedger(allocator, .{
            .max_slots = cfg.max_batch_size,
            .total_pages = cfg.total_kv_pages,
            .page_size = cfg.page_size,
            .bytes_per_page = cfg.bytes_per_page,
            .state_kinds = cfg.state_kinds,
        }, ledger) catch |err| return switch (err) {
            error.OutOfMemory => Error.OutOfMemory,
            error.WrongThread => Error.WrongThread,
            else => Error.InvalidConfig,
        };
        errdefer slot_pool.deinit();
        const items_a = allocator.alloc(StepItem, cfg.max_batch_size) catch return Error.OutOfMemory;
        errdefer allocator.free(items_a);
        const items_b = allocator.alloc(StepItem, cfg.max_batch_size) catch return Error.OutOfMemory;
        errdefer allocator.free(items_b);
        const plan_order = allocator.alloc(Handle, cfg.max_batch_size) catch return Error.OutOfMemory;

        ledger.has_scheduler = true;
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .ledger = ledger,
            .owns_ledger = false,
            .slot_pool = slot_pool,
            .radix_cache = .initForLedger(allocator, ledger, cfg.radix_max_bytes),
            .plan_items = .{ items_a, items_b },
            .plan_order = plan_order,
            .ready_places = cfg.max_batch_size,
        };
    }

    pub fn deinit(self: *Scheduler) void {
        // Unpin every active slot's radix chain first so all radix-held pages can be released
        // back to the shared ledger before tearing down `slot_pool` and `radix_cache`.
        for (self.slot_pool.activeSlots()) |sh| {
            if (self.slot_pool.get(sh)) |s| {
                if (s.prefix_pin.isValid()) {
                    self.radix_cache.unpinChain(s.prefix_pin) catch {};
                    s.prefix_pin = Handle.invalid;
                }
            } else |_| {}
        }
        var buf: [256]u32 = undefined;
        while (true) {
            const res = self.radix_cache.trimCollect(std.math.maxInt(u64), &buf);
            if (res.freed_pages == 0) break;
            for (buf[0..res.freed_pages]) |pid| {
                self.ledger.releaseRadixPage(pid) catch {};
            }
        }
        for (self.pending.items) |req| {
            self.allocator.free(req.prompt_tokens);
        }
        self.pending.deinit(self.allocator);
        self.active_map.deinit(self.allocator);
        for (self.plan_items) |items| self.allocator.free(items);
        self.allocator.free(self.plan_order);
        self.slot_pool.deinit();
        self.radix_cache.deinit();
        self.ledger.has_scheduler = false;
        if (self.owns_ledger) {
            self.ledger.deinit();
            self.allocator.destroy(self.ledger);
        }
    }

    // ── Memory Budget & Admission Controller ─────────────────────────────────

    pub fn effectiveMemoryBudget(self: *const Scheduler) u64 {
        return @min(self.cfg.memory_budget_bytes, @as(u64, self.cfg.total_kv_pages) *| self.cfg.bytes_per_page);
    }

    /// The budget minus the live reservations, the cached pages and the pages that the ledger still drains: a step
    /// that runs uses those, although their request was cancelled or they were evicted from the cache.
    /// `transient_extra_bytes` of a cancelled request count as free at once, also while its step still runs.
    pub fn availableMemoryBytes(self: *const Scheduler) u64 {
        const draining = @as(u64, self.ledger.stats().draining_pages) *| self.cfg.bytes_per_page;
        const used = self.live_reserved_bytes +| self.radix_cache.evictableBytes() +| draining;
        return self.effectiveMemoryBudget() -| used;
    }

    /// The part of `prompt_tokens` that may come from the cache. Every prefix lookup of the scheduler uses it, so that
    /// the bill counts the same pages that the admission attaches.
    fn restorable(prompt_tokens: []const i32) []const i32 {
        const len: u32 = @intCast(@min(prompt_tokens.len, std.math.maxInt(u32)));
        return prompt_tokens[0..restore_point.maxRestoreTokens(len)];
    }

    /// Compute the prompt-aware memory admission `Bill` (read-only, zero side effects).
    /// Credits ONLY provably reclaimable cache bytes (excluding both active pinned chains AND
    /// any unpinned prefix this prompt itself will restore and pin).
    pub fn computeBill(
        self: *const Scheduler,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        skip_prefix_cache: bool,
        transient_extra_bytes: u64,
    ) Bill {
        const total_tokens: u32 = @intCast(@min(prompt_tokens.len + @as(usize, max_new_tokens), std.math.maxInt(u32)));
        const total_pages = self.slot_pool.pagesForTokens(total_tokens);
        const peek = if (skip_prefix_cache) radix_mod.PeekResult{} else self.radix_cache.peekPrefix(restorable(prompt_tokens));
        const new_pages = total_pages -| peek.matched_pages;
        const needed = (@as(u64, new_pages) *| self.cfg.bytes_per_page) +| transient_extra_bytes;
        const evictable = self.radix_cache.evictableBytes();
        const reclaimable = if (skip_prefix_cache)
            self.radix_cache.reclaimableBytes()
        else
            self.radix_cache.reclaimableBytesFor(restorable(prompt_tokens));

        return .{
            .needed = needed,
            .available = self.availableMemoryBytes(),
            .evictable = evictable,
            .reclaimable = reclaimable,
            .chunk = self.promptPiece().tokens,
        };
    }

    /// The answer of `fit` for a request that would arrive now, behind the old requests in the queue.
    pub fn checkAdmission(
        self: *const Scheduler,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        skip_prefix_cache: bool,
        transient_extra_bytes: u64,
        out_bill: ?*Bill,
    ) AdmissionVerdict {
        const answer = self.fit(prompt_tokens, max_new_tokens, skip_prefix_cache, transient_extra_bytes, .ofQueue(self));
        if (out_bill) |b| b.* = answer.bill;
        return answer.verdict;
    }

    /// The memory of a whole request, without credit for cached pages: they stay in memory while it runs.
    fn fullBytes(self: *const Scheduler, prompt_len: usize, max_new_tokens: u32, transient_extra_bytes: u64) u64 {
        const tokens: u32 = @intCast(@min(prompt_len + @as(usize, max_new_tokens), std.math.maxInt(u32)));
        return (@as(u64, self.slot_pool.pagesForTokens(tokens)) *| self.cfg.bytes_per_page) +| transient_extra_bytes;
    }

    /// `Ledger.takeReleasedStates`: on a shared ledger, also the handles of its other users come out here.
    pub fn takeReleasedStates(self: *Scheduler, out: []u64) Error!usize {
        return self.ledger.takeReleasedStates(out) catch return Error.WrongThread;
    }

    /// Evict at least `want_bytes` from `radix_cache` and release radix refs in `self.ledger`
    /// (`#409` B11; pages still pinned by an in-flight lease transition cleanly to `.draining`).
    /// The result counts only the pages that are free now, so it can be less than `want_bytes`.
    pub fn evictFromCache(self: *Scheduler, want_bytes: u64) Error!radix_mod.TrimResult {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        var total: radix_mod.TrimResult = .{};

        var buf: [256]u32 = undefined;
        var evicted_bytes: u64 = 0;
        while (evicted_bytes < want_bytes) {
            const res = self.radix_cache.trimCollect(want_bytes - evicted_bytes, &buf);
            if (res.freed_pages == 0) break;
            evicted_bytes += res.freed_bytes;
            var released_pages: u32 = 0;
            for (buf[0..res.freed_pages]) |pid| {
                self.ledger.releaseRadixPage(pid) catch continue;
                const state = self.ledger.pageState(pid) catch continue;
                if (state == .free) released_pages += 1;
            }
            total.freed_bytes += @as(u64, released_pages) * self.cfg.bytes_per_page;
            total.freed_pages += released_pages;
            total.evicted_nodes += res.evicted_nodes;
        }
        return total;
    }

    /// Trim excess cache residency above `radix_max_bytes` (if configured).
    fn enforceRadixCap(self: *Scheduler) radix_mod.TrimResult {
        const over = self.radix_cache.overBudgetBytes();
        if (over == 0) return .{};
        return self.evictFromCache(over) catch .{};
    }

    // ── Submission & Cancellation ────────────────────────────────────────────

    fn requestExists(self: *const Scheduler, request_id: u64) bool {
        if (self.active_map.contains(request_id)) return true;
        for (self.pending.items) |p| {
            if (p.request_id == request_id) return true;
        }
        return false;
    }

    pub fn submit(self: *Scheduler, req: SubmitRequest) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        if (req.request_id == 0 or req.prompt_tokens.len == 0 or req.max_new_tokens == 0) {
            return Error.InvalidRequest;
        }
        if (self.requestExists(req.request_id)) {
            return Error.DuplicateRequestId;
        }

        const verdict = self.checkAdmission(
            req.prompt_tokens,
            req.max_new_tokens,
            req.skip_prefix_cache,
            req.transient_extra_bytes,
            null,
        );
        if (verdict == .refuse) {
            return Error.RefusedMemory;
        }

        const prompt_copy = self.allocator.dupe(i32, req.prompt_tokens) catch return Error.OutOfMemory;
        errdefer self.allocator.free(prompt_copy);

        var flags: u8 = 0;
        if (req.exclusive) flags |= SUBMIT_FLAG_EXCLUSIVE;
        if (req.skip_prefix_cache) flags |= SUBMIT_FLAG_SKIP_PREFIX_CACHE;
        if (req.speculative_enabled) flags |= SUBMIT_FLAG_SPECULATIVE;

        self.pending.append(self.allocator, .{
            .request_id = req.request_id,
            .prompt_tokens = prompt_copy,
            .max_new_tokens = req.max_new_tokens,
            .priority = req.priority,
            .flags = flags,
            .transient_extra_bytes = req.transient_extra_bytes,
            .arrival = self.next_arrival,
            .waiting_since_step = self.step_counter,
        }) catch return Error.OutOfMemory;
        self.next_arrival += 1;
    }

    /// Cancel a pending or active request cleanly (idempotent: returns `false` if unknown).
    /// Enforces owner-thread affinity (`B09`) and ends the ledger sequence before retiring slot
    /// state (`B08`).
    pub fn cancel(self: *Scheduler, request_id: u64) Error!bool {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        // 1. Check pending queue.
        for (self.pending.items, 0..) |req, idx| {
            if (req.request_id == request_id) {
                self.allocator.free(req.prompt_tokens);
                _ = self.pending.orderedRemove(idx);
                return true;
            }
        }
        // 2. Check active slots (B08: end ledger sequence before removing active_map/slot state).
        const slot_handle = self.active_map.get(request_id) orelse return false;
        try self.teardownSlot(slot_handle, false);
        _ = self.active_map.remove(request_id);
        return true;
    }

    /// Commit prefix (if requested), end the sequence in `self.ledger` BEFORE releasing slot state
    /// (`#409` B08), unpin the radix chain, and release reservation.
    fn teardownSlot(self: *Scheduler, slot_handle: Handle, commit_prefix: bool) Error!void {
        const s = self.slot_pool.get(slot_handle) catch return Error.StaleHandle;
        if (commit_prefix and (s.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) == 0) {
            self.commitSlotPrefixToCache(slot_handle, std.math.maxInt(u32));
        }
        const pin_to_release = s.prefix_pin;
        const reserved = s.reserved_bytes;

        // End ledger sequence and retire slot FIRST; if `ledger.end` fails, slot/pin/reservation
        // remain intact (no half-torn-down state, B08).
        self.slot_pool.releaseImmediate(slot_handle) catch |err| return switch (err) {
            error.WrongThread => Error.WrongThread,
            error.ActiveLease => Error.ActiveLease,
            error.StaleHandle => Error.StaleHandle,
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidPhase,
        };

        if (pin_to_release.isValid()) {
            self.radix_cache.unpinChain(pin_to_release) catch {};
        }
        self.live_reserved_bytes -|= reserved;
        _ = self.enforceRadixCap();
    }

    /// Commit any full uncommitted KV pages on `slot_handle` into `radix_cache`, retaining radix
    /// refs and authoritative `committed_tokens` in `self.ledger` via `retainCommittedPages`
    /// (`#409` B03/B11), releasing extra refs for already-cached prefix pages, and transferring
    /// the slot's per-holder pin. Only the first `max_tokens` tokens go into the cache.
    fn commitSlotPrefixToCache(self: *Scheduler, slot_handle: Handle, max_tokens: u32) void {
        const s = self.slot_pool.get(slot_handle) catch return;
        const seq = self.slot_pool.seqHandle(slot_handle) catch return;
        const ps: usize = self.cfg.page_size;
        const cur_len = self.slot_pool.kvLen(slot_handle) catch return;
        const pages = self.slot_pool.pageTable(slot_handle) catch return;
        const committed_tokens = @min(@as(usize, @min(cur_len, max_tokens)), s.tokens.items.len);
        const full_pages = @min(committed_tokens / ps, pages.len);
        if (full_pages == 0) return;

        const full_tokens: u32 = @intCast(full_pages * ps);
        const exact_ssm = self.slot_pool.ssmHandleAt(slot_handle, full_tokens) catch 0;

        // Donate full committed pages through `Ledger.retainCommittedPages` so every newly cached
        // page gets authoritative `committed_tokens` and a `radix_ref` atomically (B03/B11).
        const retained_buf = self.allocator.alloc(u32, full_pages) catch return;
        defer self.allocator.free(retained_buf);
        const n_retained = self.ledger.retainCommittedPages(seq, full_tokens, retained_buf) catch return;
        if (n_retained == 0) return;

        const retained_pages = retained_buf[0..n_retained];
        const retained_tokens: u32 = @intCast(n_retained * ps);
        const ssm_for_insert = if (retained_tokens == full_tokens) exact_ssm else (self.slot_pool.ssmHandleAt(slot_handle, retained_tokens) catch 0);

        const ins = self.radix_cache.insertPrefixWithSsm(
            s.tokens.items[0..retained_tokens],
            retained_pages,
            ssm_for_insert,
        ) catch {
            for (retained_pages) |pid| {
                self.ledger.releaseRadixPage(pid) catch {};
            }
            return;
        };

        // Keep `radix_ref` ONLY for pages newly adopted by `radix_cache` (`[reused..reused+inserted)`);
        // drop the temporary ref for already-cached prefix pages (and any trailing pages not adopted).
        const adopt_start = ins.reused_pages;
        const adopt_end = adopt_start + ins.inserted_pages;
        for (retained_pages, 0..) |pid, idx| {
            if (idx < adopt_start or idx >= adopt_end) {
                self.ledger.releaseRadixPage(pid) catch {};
            }
        }

        if (ins.inserted_pages > 0) {
            // Pages now live in `radix_cache.evictableBytes()`; drop them from `live_reserved_bytes`
            // so memory accounting never double-counts cached pages.
            const shift_bytes = @min(s.reserved_bytes, ins.inserted_bytes);
            s.reserved_bytes -= shift_bytes;
            self.live_reserved_bytes -|= shift_bytes;
        }

        // Acquire the new per-holder pin before releasing the previous one so shared ancestors
        // are never transiently unpinned.
        if (ins.leaf_node.isValid()) {
            if (self.radix_cache.pinChain(ins.leaf_node)) |new_pin| {
                if (s.prefix_pin.isValid()) {
                    self.radix_cache.unpinChain(s.prefix_pin) catch {};
                }
                s.prefix_pin = new_pin;
            } else |_| {}
        }
        s.shared_prefix_pages = @intCast(n_retained);
    }

    // ── Admission Scheduling (Fairness, Priority, Exclusivity, Boundary) ─────

    fn hasActiveExclusive(self: *const Scheduler) bool {
        for (self.slot_pool.activeSlots()) |sh| {
            const s = self.slot_pool.getConst(sh) catch continue;
            if ((s.flags & SUBMIT_FLAG_EXCLUSIVE) != 0) return true;
        }
        return false;
    }

    /// A request that can get work now: a slot, or a part of its prompt.
    const Candidate = struct {
        arrival: u64,
        overdue: bool,
        short: bool,
        priority: u8,
    };

    /// The only order of requests, for slots and for prompt parts. `earliest` is the first arrival among the
    /// candidates. If it is overdue, it goes first. The others go by short prompt, then priority, then arrival.
    /// Only the earliest one can go first for its wait, so that long prompts do not take turns.
    fn goesBefore(earliest: u64, a: Candidate, b: Candidate) bool {
        const a_first = a.overdue and a.arrival == earliest;
        if (a_first != (b.overdue and b.arrival == earliest)) return a_first;
        if (a.short != b.short) return a.short;
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.arrival < b.arrival;
    }

    /// The wait counts from the last step in which the request went first, not from its arrival. Otherwise each prompt
    /// that needs more steps than the limit would stop all short ones.
    fn waitedLong(self: *const Scheduler, waiting_since_step: u64) bool {
        return self.step_counter -| waiting_since_step >= self.starvation_age_steps;
    }

    /// A short prompt goes before others while a prompt is being processed. `tail` is what is left of it to process.
    fn isShort(self: *const Scheduler, tail: u32, priority: u8, flags: u8) bool {
        if (self.slot_pool.prefilling_count == 0) return false;
        if ((flags & SUBMIT_FLAG_EXCLUSIVE) != 0) return false;
        if (tail <= self.cfg.boundary_max_tail) return true;
        return priority == @backingInt(Priority.high) and tail <= self.cfg.priority_max_tail;
    }

    fn pendingCandidate(self: *const Scheduler, req: *const PendingRequest) Candidate {
        const priority = @backingInt(req.priority);
        return .{
            .arrival = req.arrival,
            .overdue = self.waitedLong(req.waiting_since_step) or self.oldSince(req) != null,
            .short = self.isShort(self.uncachedTailFor(req), priority, req.flags),
            .priority = priority,
        };
    }

    fn slotCandidate(self: *const Scheduler, s: *const Slot) Candidate {
        return .{
            .arrival = s.arrival,
            .overdue = self.waitedLong(s.waiting_since_step),
            .short = self.isShort(s.remainingPrefill(), s.priority, s.flags),
            .priority = s.priority,
        };
    }

    fn uncachedTailFor(self: *const Scheduler, req: *const PendingRequest) u32 {
        const total: u32 = @intCast(req.prompt_tokens.len);
        if ((req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0) return total;
        const peek = self.radix_cache.peekPrefix(restorable(req.prompt_tokens));
        return total -| peek.matched_tokens;
    }

    fn pendingBytes(self: *const Scheduler, req: *const PendingRequest) u64 {
        return self.fullBytes(req.prompt_tokens.len, req.max_new_tokens, req.transient_extra_bytes);
    }

    /// The most memory that a request of `full_bytes` can keep from others while it runs. Another request can cache the
    /// same prompt first. Then this one has its own pages and also pins the cached ones: at most one copy of each full
    /// prompt page, because running requests cache only their prompts and hold one pin.
    pub fn heldBytes(self: *const Scheduler, full_bytes: u64, prompt_len: usize, skip_prefix_cache: bool) u64 {
        if (skip_prefix_cache) return full_bytes;
        return full_bytes +| @as(u64, prompt_len / self.cfg.page_size) *| self.cfg.bytes_per_page;
    }

    /// Memory keeps the request waiting. From the first such step on, it becomes old.
    fn hold(self: *const Scheduler, req: *PendingRequest) void {
        if (req.held_since_step == null) req.held_since_step = self.step_counter;
    }

    /// The step from which a held request counts as old, or null if it is not old yet.
    fn oldSince(self: *const Scheduler, req: *const PendingRequest) ?u64 {
        const since = (req.held_since_step orelse return null) +| self.held_drain_steps;
        return if (since <= self.step_counter) since else null;
    }

    /// The memory that an old request needs together with the requests that already passed it (#1858). An old request
    /// may wait for the requests that ran before it became old, never for newcomers. So another request may pass it
    /// only if all of them fit into the budget together. The old request gets the slot of an earlier one: it waits
    /// only while an earlier one runs.
    const OldDemand = struct {
        /// 0: there is no old request.
        bytes: u64 = 0,
        exclusive: bool = false,

        fn add(self: *OldDemand, sched: *const Scheduler, req: *const PendingRequest) void {
            const since = sched.oldSince(req) orelse return;
            var bytes = sched.pendingBytes(req);
            std.debug.assert(bytes <= sched.effectiveMemoryBudget()); // `submit` refused all others
            for (sched.slot_pool.activeSlots()) |sh| {
                const s = sched.slot_pool.getConst(sh) catch continue;
                const skip_cache = (s.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
                if (s.admitted_step >= since) bytes +|= sched.heldBytes(s.full_bytes, s.prompt_len, skip_cache);
            }
            self.bytes = @max(self.bytes, bytes);
            if ((req.flags & SUBMIT_FLAG_EXCLUSIVE) != 0) self.exclusive = true;
        }

        fn ofQueue(sched: *const Scheduler) OldDemand {
            var self: OldDemand = .{};
            for (sched.pending.items) |*req| self.add(sched, req);
            return self;
        }
    };

    const Fit = struct {
        verdict: AdmissionVerdict,
        bill: Bill,
        /// For `.evict_and_admit`: how much of the cache has to go.
        evict_bytes: u64 = 0,
    };

    /// The only answer to "does it fit": never, not now, after an eviction, or now. It checks the memory budget, the
    /// free pages and the memory that the old requests in `demand` need. Slots and exclusive requests are not its concern.
    fn fit(
        self: *const Scheduler,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        skip_prefix_cache: bool,
        transient_extra_bytes: u64,
        demand: OldDemand,
    ) Fit {
        const bill = self.computeBill(prompt_tokens, max_new_tokens, skip_prefix_cache, transient_extra_bytes);
        const full = self.fullBytes(prompt_tokens.len, max_new_tokens, transient_extra_bytes);
        const budget = self.effectiveMemoryBudget();
        // Never changes for a request: every request in the queue can run when the others are done.
        if (full > budget) return .{ .verdict = .refuse, .bill = bill };
        if (demand.bytes > 0 and demand.bytes +| self.heldBytes(full, prompt_tokens.len, skip_prefix_cache) > budget) {
            return .{ .verdict = .hold_for_memory, .bill = bill };
        }
        const peek = if (skip_prefix_cache) radix_mod.PeekResult{} else self.radix_cache.peekPrefix(restorable(prompt_tokens));
        const new_pages = self.slot_pool.pagesForTokens(@intCast(prompt_tokens.len)) -| peek.matched_pages;
        const missing_pages = new_pages -| self.slot_pool.freePageCount();
        const evict_bytes = @max(bill.needed -| bill.available, @as(u64, missing_pages) *| self.cfg.bytes_per_page);
        return .{
            .verdict = if (evict_bytes == 0) .admit else if (evict_bytes <= bill.reclaimable) .evict_and_admit else .hold_for_memory,
            .bill = bill,
            .evict_bytes = evict_bytes,
        };
    }

    fn fitPending(self: *const Scheduler, req: *const PendingRequest, demand: OldDemand) Fit {
        const skip_cache = (req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
        return self.fit(req.prompt_tokens, req.max_new_tokens, skip_cache, req.transient_extra_bytes, demand);
    }

    /// The engine has the memory for `places` requests now, at most `max_batch_size`. The others wait as for a free slot.
    /// A lower number ends no request.
    pub fn setReadyPlaces(self: *Scheduler, places: u32) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        if (places > self.cfg.max_batch_size) return Error.InvalidConfig;
        self.ready_places = places;
    }

    /// How many more requests can start. One that ended still has its place while a step that uses it runs.
    fn freePlaces(self: *const Scheduler) usize {
        const l = self.ledger.stats();
        const used = l.live_slots + l.failed_slots + l.ending_slots;
        return @min(self.slot_pool.freeSlotCount(), self.ready_places -| used);
    }

    /// Admit eligible pending requests into free slots, in the order of `goesBefore`, respecting
    /// exclusive single-flight and memory admission (`fit`).
    fn admitPending(self: *Scheduler, evicted_pages: *u32, evicted_bytes: *u64) Error!void {
        while (self.pending.items.len > 0 and self.freePlaces() > 0) {
            // A request that is not old respects every old one. An old one respects the old ones before it in the queue.
            const all_old: OldDemand = .ofQueue(self);
            var old_before: OldDemand = .{};

            const active_excl = self.hasActiveExclusive();
            // The queue is in the order of arrival, so the first request that can run is the earliest.
            var earliest: u64 = undefined;
            var best: Candidate = undefined;
            var best_idx: ?usize = null;
            var best_demand: OldDemand = undefined;

            for (self.pending.items, 0..) |*req, idx| {
                const is_old = self.oldSince(req) != null;
                const demand = if (is_old) old_before else all_old;
                if (is_old) old_before.add(self, req);

                const is_excl = (req.flags & SUBMIT_FLAG_EXCLUSIVE) != 0;
                if (is_excl and active_excl) continue;

                // Behind an old request, it counts as held too, so it becomes old itself and cannot wait forever.
                const verdict = self.fitPending(req, demand).verdict;
                if ((is_excl and demand.exclusive) or verdict == .hold_for_memory) {
                    self.hold(req);
                    continue;
                }
                std.debug.assert(verdict != .refuse); // `submit` refused it

                const candidate = self.pendingCandidate(req);
                if (best_idx == null) earliest = candidate.arrival;
                if (best_idx == null or goesBefore(earliest, candidate, best)) {
                    best = candidate;
                    best_idx = idx;
                    best_demand = demand;
                }
            }

            const chosen_idx = best_idx orelse break;
            const req = self.pending.items[chosen_idx];
            const skip_cache = (req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;

            // Step A: Match & pin this request's own prefix FIRST so subsequent eviction can NEVER
            // evict the very prefix this request is restoring (the restore-before-evict invariant).
            var prefix_pin: Handle = Handle.invalid;
            var matched_tokens: u32 = 0;
            var matched_ssm: u64 = 0;
            var matched_pages_owned: ?[]u32 = null;
            defer if (matched_pages_owned) |buf| self.allocator.free(buf);
            var matched_page_count: usize = 0;

            if (!skip_cache) {
                const restore_tokens = restorable(req.prompt_tokens);
                const max_pages = restore_tokens.len / self.cfg.page_size;
                if (max_pages > 0) {
                    const matched_buf = self.allocator.alloc(u32, max_pages) catch return Error.OutOfMemory;
                    matched_pages_owned = matched_buf;

                    const m = self.radix_cache.matchPrefix(restore_tokens, matched_buf);
                    if (m.matched_pages > 0) {
                        prefix_pin = self.radix_cache.pinMatch(m) catch return Error.OutOfMemory;
                        matched_tokens = m.matched_tokens;
                        matched_page_count = m.matched_pages;
                        matched_ssm = m.ssm_checkpoint_id;
                    }
                }
            }
            errdefer if (prefix_pin.isValid()) {
                self.radix_cache.unpinChain(prefix_pin) catch {};
            };

            // Step B: Evict ONLY unpinned reclaimable cache bytes needed for memory & physical pages.
            var now = self.fitPending(&req, best_demand);
            if (now.verdict == .evict_and_admit) {
                const trim_res = try self.evictFromCache(now.evict_bytes);
                evicted_pages.* += trim_res.freed_pages;
                evicted_bytes.* += trim_res.freed_bytes;
                // A running step can still use the evicted pages. Then they are not free yet.
                now = self.fitPending(&req, best_demand);
            }
            if (now.verdict != .admit) {
                if (prefix_pin.isValid()) {
                    self.radix_cache.unpinChain(prefix_pin) catch {};
                    prefix_pin = Handle.invalid;
                }
                self.hold(&self.pending.items[chosen_idx]);
                break;
            }

            // Step C: Acquire slot from `slot_pool` and attach the pinned prefix pages.
            // An error here fails the whole plan, and the request stays in the queue. That is right for the only known
            // cause, no memory. A cause that lies in the request must end the request, not the plan.
            const slot_handle = self.slot_pool.acquire(
                req.request_id,
                req.prompt_tokens,
                req.max_new_tokens,
                @backingInt(req.priority),
                req.flags,
            ) catch |err| return fromSlotErr(err);

            if (prefix_pin.isValid() and matched_page_count > 0) {
                const mbuf = matched_pages_owned.?;
                self.slot_pool.attachPrefixPages(
                    slot_handle,
                    mbuf[0..matched_page_count],
                    matched_tokens,
                    prefix_pin,
                    matched_ssm,
                ) catch |err| {
                    self.slot_pool.releaseImmediate(slot_handle) catch {};
                    return fromSlotErr(err);
                };
                // Ownership of `prefix_pin` transferred to the slot.
                prefix_pin = Handle.invalid;
            }

            // Step D: Record reservation and map request_id -> slot_handle. The slot stays `.prefilling`:
            // at least the last prompt token still has to run (`restorable`).
            const s = self.slot_pool.get(slot_handle) catch unreachable;
            s.arrival = req.arrival;
            s.waiting_since_step = self.step_counter;
            s.admitted_step = self.step_counter;
            s.full_bytes = self.pendingBytes(&req);
            s.rollback_floor = matched_tokens;
            s.reserved_bytes = now.bill.needed;
            self.live_reserved_bytes += now.bill.needed;

            self.active_map.put(self.allocator, req.request_id, slot_handle) catch {
                self.teardownSlot(slot_handle, false) catch {};
                return Error.OutOfMemory;
            };

            // Free pending prompt copy and remove from pending list.
            self.allocator.free(req.prompt_tokens);
            _ = self.pending.orderedRemove(chosen_idx);
        }
    }

    // ── Wall-Time Interleave Feedback ────────────────────────────────────────

    /// Feed back the measured duration of a step and its `StepPlan.total_tokens`. The scheduler needs it for the size
    /// of the prefill chunks (`promptPiece`), and to schedule `chunk_ns * share / (1 - share)` of decode work between
    /// them.
    pub fn recordStepDuration(self: *Scheduler, kind: StepKind, total_tokens: u32, elapsed_ns: u64) void {
        if (elapsed_ns == 0) return;
        switch (kind) {
            .prefill_chunk => {
                if (total_tokens > 0) {
                    self.prompt_ns = self.prompt_ns / 2 +| elapsed_ns;
                    self.prompt_tokens = self.prompt_tokens / 2 + total_tokens;
                }
                if (self.cfg.decode_share_bps == 0) {
                    self.decode_budget_ns = 0;
                } else {
                    const num: u128 = @as(u128, elapsed_ns) * @as(u128, self.cfg.decode_share_bps);
                    const den: u128 = @as(u128, 10_000 - self.cfg.decode_share_bps);
                    const q = num / den;
                    self.decode_budget_ns = @intCast(@min(q, std.math.maxInt(u64)));
                }
                self.decode_spent_ns = 0;
            },
            .decode_batch => {
                self.decode_spent_ns +|= elapsed_ns;
                self.last_decode_step_ns = elapsed_ns;
            },
            .idle => {},
        }
    }

    const PromptPiece = struct {
        tokens: u32,
        /// With the short rest of a prompt, it may have up to this many.
        most: u32,
    };

    fn smallestPiece(self: *const Scheduler) u32 {
        return @min(self.cfg.max_prefill_chunk_tokens, self.cfg.interleave_prefill_chunk_tokens);
    }

    /// How many prompt tokens a step of `pause_ms` takes, by the measured steps.
    fn tokensIn(self: *const Scheduler, pause_ms: u128) u32 {
        return @intCast(@min(pause_ms * std.time.ns_per_ms * self.prompt_tokens / self.prompt_ns, self.cfg.max_prefill_chunk_tokens));
    }

    /// The only owner of the size of a prefill chunk: how many prompt tokens the next prefill step takes, for all its
    /// prompts together. If nobody decodes, it is the largest size. Otherwise the chunk stops the slots that decode,
    /// and the pause that it may take follows the share of the prompts among all slots. Requests in the queue do not
    /// count: they wait for the ones that run, and larger chunks would only slow those down.
    fn promptPiece(self: *const Scheduler) PromptPiece {
        const largest = self.cfg.max_prefill_chunk_tokens;
        const decoding: u128 = self.slot_pool.decoding_count;
        if (decoding == 0) return .{ .tokens = largest, .most = largest };
        const smallest = self.smallestPiece();
        if (self.prompt_tokens == 0) return .{ .tokens = smallest, .most = smallest };

        const prompts: u128 = @max(1, self.slot_pool.prefilling_count);
        const min_ms: u128 = self.cfg.interleave_min_pause_ms;
        const more_ms: u128 = self.cfg.interleave_max_pause_ms - self.cfg.interleave_min_pause_ms;
        const fitting = self.tokensIn(min_ms + more_ms * prompts / (prompts + decoding));
        const max_tokens = self.tokensIn(self.cfg.interleave_max_pause_ms);
        const tokens: u32 = if (fitting == largest)
            largest
        else blk: {
            const rem = fitting % smallest;
            const base = fitting - rem;
            const up = base +| smallest;
            const rounded = if (rem >= smallest - rem and up <= max_tokens) up else base;
            break :blk std.math.clamp(rounded, smallest, largest);
        };
        return .{ .tokens = tokens, .most = @max(tokens, max_tokens) };
    }

    fn shouldInterleaveDecode(self: *const Scheduler) bool {
        if (self.slot_pool.decoding_count == 0) return false;
        if (self.owed_decode_rounds > 0) return true;
        if (self.decode_budget_ns > 0 and
            self.decode_spent_ns +| (self.last_decode_step_ns / 2) < self.decode_budget_ns and
            self.interleave_decode_streak < self.cfg.max_interleave_decode_rounds)
        {
            return true;
        }
        return false;
    }

    // ── Pooled Step Planner ──────────────────────────────────────────────────

    /// Admit eligible pending requests and form the next deterministic `StepPlan`
    /// (`.idle`, `.prefill_chunk`, or `.decode_batch`). The items of the last plan stay valid, those before it do not.
    pub fn planNextStep(self: *Scheduler) Error!StepPlan {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        self.step_counter += 1;

        var plan: StepPlan = .{
            .step_id = @intCast(@min(self.step_counter, std.math.maxInt(u32))),
        };

        try self.admitPending(&plan.evicted_pages, &plan.evicted_bytes);
        self.plan_turn +%= 1; // only for a plan that comes out: the last one has to stay valid after an error

        const has_prefill = self.slot_pool.prefilling_count > 0;
        const has_decode = self.slot_pool.decoding_count > 0;

        if (!has_prefill and !has_decode) {
            plan.kind = @backingInt(StepKind.idle);
            return plan;
        }

        const pick_decode = if (!has_prefill)
            true
        else if (!has_decode)
            false
        else
            self.shouldInterleaveDecode();

        if (pick_decode) {
            if (has_prefill) {
                self.owed_decode_rounds -|= 1;
                self.interleave_decode_streak += 1;
            } else {
                self.owed_decode_rounds = 0;
                self.interleave_decode_streak = 0;
            }
            self.fillDecodeBatchPlan(&plan);
        } else {
            self.interleave_decode_streak = 0;
            self.decode_spent_ns = 0;
            self.decode_budget_ns = 0;
            self.owed_decode_rounds = self.cfg.interleave_decode_rounds;
            self.fillPrefillChunkPlan(&plan);
        }

        return plan;
    }

    fn fillPrefillChunkPlan(self: *Scheduler, plan: *StepPlan) void {
        plan.kind = @backingInt(StepKind.prefill_chunk);

        const pre_slots = self.slot_pool.prefillingSlots();
        if (pre_slots.len == 0) {
            plan.kind = @backingInt(StepKind.idle);
            return;
        }

        const ordered = self.plan_order[0..pre_slots.len];
        @memcpy(ordered, pre_slots);

        var earliest: u64 = std.math.maxInt(u64);
        for (ordered) |sh| {
            const s = self.slot_pool.getConst(sh) catch unreachable;
            earliest = @min(earliest, s.arrival);
        }
        const Order = struct {
            sched: *const Scheduler,
            earliest: u64,
            fn lessThan(ctx: @This(), a: Handle, b: Handle) bool {
                const sa = ctx.sched.slot_pool.getConst(a) catch unreachable;
                const sb = ctx.sched.slot_pool.getConst(b) catch unreachable;
                return goesBefore(ctx.earliest, ctx.sched.slotCandidate(sa), ctx.sched.slotCandidate(sb));
            }
        };
        std.sort.pdq(Handle, ordered, Order{ .sched = self, .earliest = earliest }, Order.lessThan);

        const piece = self.promptPiece();
        const smallest = self.smallestPiece();
        var budget = piece.tokens;

        const items = self.plan_items[self.plan_turn];
        var item_idx: usize = 0;
        var total_toks: u32 = 0;
        for (ordered) |sh| {
            if (budget == 0) break;
            const s = self.slot_pool.get(sh) catch continue;
            const rem = s.remainingPrefill();
            if (rem == 0) continue;
            // Every part has a fixed cost, so a short one is slow for each token. The short rest of a prompt goes into
            // the part before it, and the few tokens that others leave over are only for a prompt that they finish.
            const with_rest = rem > budget and rem - budget < smallest and rem <= piece.most - total_toks;
            const take = if (with_rest) rem else @min(rem, budget);
            if (item_idx > 0 and take < rem and take < smallest) continue;
            // What an earlier one in this step leaves over is no turn: it can be a single token.
            if (item_idx == 0) s.waiting_since_step = self.step_counter;

            var flags: u8 = 0;
            if (s.cached_prefix_tokens > 0) flags |= STEP_ITEM_FLAG_PREFIX_RESTORED;
            if (take == rem) flags |= STEP_ITEM_FLAG_LAST_PREFILL_CHUNK;
            if ((s.flags & SUBMIT_FLAG_SPECULATIVE) != 0) flags |= STEP_ITEM_FLAG_SPECULATIVE;

            const klen = self.slot_pool.kvLen(sh) catch 0;
            const ssm_h = self.slot_pool.ssmStateHandle(sh) catch 0;
            items[item_idx] = .{
                .request_id = s.request_id,
                .slot_handle = s.handle,
                .priority = s.priority,
                .flags = flags,
                .token_offset = s.prefilled_tokens,
                .token_count = take,
                .draft_width = 0,
                .cache_restore_offset = s.cached_prefix_tokens,
                .kv_len = klen,
                .ssm_checkpoint_handle = ssm_h,
            };
            item_idx += 1;
            budget -|= take;
            total_toks += take;
        }

        plan.items = items.ptr;
        plan.item_count = @intCast(item_idx);
        plan.total_tokens = total_toks;
        if (item_idx == 0) plan.kind = @backingInt(StepKind.idle);
    }

    fn fillDecodeBatchPlan(self: *Scheduler, plan: *StepPlan) void {
        plan.kind = @backingInt(StepKind.decode_batch);

        const dec_slots = self.slot_pool.decodingSlots();
        if (dec_slots.len == 0) {
            plan.kind = @backingInt(StepKind.idle);
            return;
        }

        const ordered = self.plan_order[0..dec_slots.len];
        @memcpy(ordered, dec_slots);

        // Deterministic ascending table slot order for bit-for-bit reproducible batched forwards.
        const asc = struct {
            fn lessThan(_: void, a: Handle, b: Handle) bool {
                return a.slot < b.slot;
            }
        };
        std.sort.pdq(Handle, ordered, {}, asc.lessThan);

        const batch_allows_spec = ordered.len <= self.cfg.batch_spec_max_slots;
        const items = self.plan_items[self.plan_turn];
        var item_idx: usize = 0;
        var total_toks: u32 = 0;

        for (ordered) |sh| {
            const s = self.slot_pool.getConst(sh) catch continue;
            const rem = s.remainingDecode();
            if (rem == 0) continue;

            const slot_spec = batch_allows_spec and
                ((s.flags & SUBMIT_FLAG_SPECULATIVE) != 0) and
                self.cfg.max_draft_tokens > 0 and
                rem > 1;
            const draft_w: u16 = if (slot_spec)
                @intCast(@min(@as(u32, self.cfg.max_draft_tokens), rem - 1))
            else
                0;
            const tok_count: u32 = 1 + @as(u32, draft_w);

            var flags: u8 = 0;
            if (s.cached_prefix_tokens > 0) flags |= STEP_ITEM_FLAG_PREFIX_RESTORED;
            if (draft_w > 0) flags |= STEP_ITEM_FLAG_SPECULATIVE;

            const klen = self.slot_pool.kvLen(sh) catch 0;
            const ssm_h = self.slot_pool.ssmStateHandle(sh) catch 0;
            items[item_idx] = .{
                .request_id = s.request_id,
                .slot_handle = s.handle,
                .priority = s.priority,
                .flags = flags,
                .token_offset = klen,
                .token_count = tok_count,
                .draft_width = draft_w,
                .cache_restore_offset = s.cached_prefix_tokens,
                .kv_len = klen,
                .ssm_checkpoint_handle = ssm_h,
            };
            item_idx += 1;
            total_toks += tok_count;
        }

        plan.items = items.ptr;
        plan.item_count = @intCast(item_idx);
        plan.total_tokens = total_toks;
        if (item_idx == 0) plan.kind = @backingInt(StepKind.idle);
    }

    // ── Execution Commits & Speculative Rollback (Handle-Checked) ────────────

    fn resolveActiveSlot(self: *Scheduler, slot_handle: Handle) Error!*Slot {
        const s = self.slot_pool.get(slot_handle) catch return Error.StaleHandle;
        const mapped = self.active_map.get(s.request_id) orelse return Error.StaleHandle;
        if (!Handle.eql(mapped, slot_handle)) return Error.StaleHandle;
        return s;
    }

    /// Commit `tokens_processed` of prefill progress for `slot_handle`.
    /// Rejects stale/retired handles with `Error.StaleHandle` (even if the same `request_id`
    /// or slot index was later reused). When prefill completes, commits full prompt pages into
    /// `radix_cache` and transitions the slot `.prefilling -> .decoding`.
    pub fn commitPrefill(self: *Scheduler, slot_handle: Handle, tokens_processed: u32, ssm_handle: u64) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = try self.resolveActiveSlot(slot_handle);
        if (s.phase != .prefilling) return Error.InvalidPhase;

        if (self.owns_ledger) {
            const target_len = @min(s.prompt_len, s.prefilled_tokens +| tokens_processed);
            const need_pages = self.slot_pool.pagesForTokens(target_len);
            const cur_pages: u32 = @intCast((self.slot_pool.pageTable(slot_handle) catch return Error.StaleHandle).len);
            if (need_pages > cur_pages) {
                const delta = need_pages - cur_pages;
                if (self.slot_pool.freePageCount() < delta) {
                    const deficit_pages = delta - self.slot_pool.freePageCount();
                    _ = try self.evictFromCache(@as(u64, deficit_pages) * self.cfg.bytes_per_page);
                }
            }
        }

        self.slot_pool.advancePrefill(slot_handle, tokens_processed, ssm_handle) catch |err| return fromSlotErr(err);

        if (s.prefilled_tokens >= s.prompt_len) {
            if ((s.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) == 0) {
                // A rollback goes back to the last checkpoint and processes the rest of the prompt again. Those pages
                // stay with the request: in the cache, another one could pin them, and the pool could have no others.
                const checkpoints = self.ledger.seqRecurrentCheckpoints(s.seq) catch return Error.StaleHandle;
                s.rollback_floor = restore_point.restorePoint(self.cfg.state_kinds, s.prompt_len, checkpoints).token_pos;
                self.commitSlotPrefixToCache(slot_handle, s.rollback_floor);
            }
            self.slot_pool.transition(slot_handle, .decoding) catch return Error.InvalidPhase;
            _ = self.enforceRadixCap();
        }
    }

    /// Commit accepted decode tokens for `slot_handle`.
    /// Rejects stale/retired handles with `Error.StaleHandle`. On `hit_eos` or
    /// `generated_tokens >= max_new_tokens`, commits full generated pages into `radix_cache`,
    /// ends the ledger sequence, unpins prefix chain, and releases the slot cleanly.
    pub fn commitDecode(
        self: *Scheduler,
        slot_handle: Handle,
        accepted_tokens: []const i32,
        hit_eos: bool,
        ssm_handle: u64,
    ) Error!bool {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = try self.resolveActiveSlot(slot_handle);
        if (s.phase != .decoding) return Error.InvalidPhase;

        if (self.owns_ledger) {
            const cur_len = self.slot_pool.kvLen(slot_handle) catch return Error.StaleHandle;
            const target_len = cur_len +| @as(u32, @intCast(accepted_tokens.len));
            const need_pages = self.slot_pool.pagesForTokens(target_len);
            const cur_pages: u32 = @intCast((self.slot_pool.pageTable(slot_handle) catch return Error.StaleHandle).len);
            if (need_pages > cur_pages) {
                const delta = need_pages - cur_pages;
                if (self.slot_pool.freePageCount() < delta) {
                    const deficit_pages = delta - self.slot_pool.freePageCount();
                    _ = try self.evictFromCache(@as(u64, deficit_pages) * self.cfg.bytes_per_page);
                }
            }
        }

        self.slot_pool.appendDecodedTokens(slot_handle, accepted_tokens, ssm_handle) catch |err| return fromSlotErr(err);

        if (hit_eos or s.generated_tokens >= s.max_new_tokens) {
            const req_id = s.request_id;
            try self.teardownSlot(slot_handle, true);
            _ = self.active_map.remove(req_id);
            return true;
        }
        return false;
    }

    /// Rewind `rejected_tokens` from an active `.decoding` slot on speculative verification mismatch.
    /// Rejects stale/retired handles with `Error.StaleHandle`.
    pub fn rollbackSpeculative(self: *Scheduler, slot_handle: Handle, rejected_tokens: u32) Error!RollbackResult {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        _ = try self.resolveActiveSlot(slot_handle);
        return self.slot_pool.rewindSpeculative(slot_handle, rejected_tokens) catch |err| return switch (err) {
            error.StaleHandle => Error.StaleHandle,
            error.WrongThread => Error.WrongThread,
            error.ActiveLease => Error.ActiveLease,
            error.InvalidTransition => Error.InvalidPhase,
            else => Error.InvalidRequest,
        };
    }

    // ── Introspection ────────────────────────────────────────────────────────

    pub fn slotForRequest(self: *const Scheduler, request_id: u64) ?Handle {
        return self.active_map.get(request_id);
    }

    pub fn pendingCount(self: *const Scheduler) usize {
        return self.pending.items.len;
    }

    pub fn activeSlotCount(self: *const Scheduler) usize {
        return self.slot_pool.active_count;
    }

    pub fn stats(self: *const Scheduler) SchedulerStats {
        return .{
            .pending_count = @intCast(self.pending.items.len),
            .active_slots = @intCast(self.slot_pool.active_count),
            .prefilling_slots = @intCast(self.slot_pool.prefilling_count),
            .decoding_slots = @intCast(self.slot_pool.decoding_count),
            .free_pages = self.slot_pool.freePageCount(),
            .cached_pages = @intCast(self.radix_cache.cachedPageCount()),
            .total_steps = self.step_counter,
            .live_reserved_bytes = self.live_reserved_bytes,
            .evictable_cache_bytes = self.radix_cache.evictableBytes(),
            .reclaimable_cache_bytes = self.radix_cache.reclaimableBytes(),
            .available_memory_bytes = self.availableMemoryBytes(),
        };
    }
};
