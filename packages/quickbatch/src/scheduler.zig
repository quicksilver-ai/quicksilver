//! `Scheduler` — Continuous Batching, Memory Admission & Chunked Prefill-Interleave Planner
//! backed by a single shared `quicksilver.kv.Ledger`.
//!
//! Integrates `RadixPrefixCache` and `SlotPool` over one borrowed `*kv.Ledger` (`B10`):
//! - Memory admission controller with `Bill.fits()` / `Bill.fitsAfterEviction()` crediting ONLY
//!   provably `reclaimable` cache bytes (never pinned residency or the prompt's own matched prefix).
//! - Priority (`background` / `normal` / `high`) + anti-starvation aging + exclusive single-flight
//!   admission without head-of-line blocking + memory-hold drain guard.
//! - Chunked prefill budgeting with deterministic count- and wall-time-weighted decode interleaving
//!   (`decode_share_bps`) plus chunk-boundary preemption for small / high-priority prompts.
//! - Zero-allocation `B=1..64` `StepPlan` output carrying 64-bit `SeqHandle`s (`B08`) and NO
//!   caller-copy `kv_len` fact; uses `Ledger.planBind` to pre-evict reclaimable cache pages before
//!   execution so Phase-1 `bind` allocates pages upfront (`B02`).
//! - Commits read committed length and tokens exclusively from the ledger (`B03`), and mid-step
//!   cancellation ends the handle in the ledger (`ending`/`draining`, `B07`).

const std = @import("std");
const kv = @import("quicksilver").kv;
const radix_mod = @import("radix_cache.zig");
const slot_mod = @import("slot_pool.zig");

const Allocator = std.mem.Allocator;

pub const RadixPrefixCache = radix_mod.RadixPrefixCache;
pub const SlotPool = slot_mod.SlotPool;
pub const Slot = slot_mod.Slot;
pub const SlotPhase = slot_mod.SlotPhase;
pub const RollbackResult = slot_mod.RollbackResult;

pub const MAX_BATCH_SIZE: usize = 64;
pub const MAX_DECODE_SHARE_BPS: u16 = 9000;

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
    ActiveLease,
    RefusedMemory,
    OutOfKvPages,
    WrongThread,
    OutOfMemory,
};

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
/// Proven invariant:
/// - `evictable`: total resident cache bytes (pinned + unpinned).
/// - `reclaimable`: bytes provably freeable right now (excluding pinned nodes AND any unpinned
///   prefix that this prompt itself will match and pin upon restore).
/// - `fitsAfterEviction()` credits ONLY `reclaimable`, NEVER `evictable`.
pub const Bill = extern struct {
    needed: u64 = 0,
    available: u64 = 0,
    evictable: u64 = 0,
    reclaimable: u64 = 0,
    chunk: u64 = 0,

    pub fn fits(self: Bill) bool {
        return self.needed <= self.available;
    }

    pub fn evictionCredit(self: Bill) u64 {
        return self.reclaimable;
    }

    pub fn fitsAfterEviction(self: Bill) bool {
        return self.needed <= self.available +| self.evictionCredit();
    }

    pub fn pinnedResidentBytes(self: Bill) u64 {
        return self.evictable -| self.evictionCredit();
    }
};

pub const SchedulerConfig = extern struct {
    max_batch_size: u16 = 64,
    max_draft_tokens: u16 = 8,
    /// Speculative decoding is enabled when active decode batch `<= batch_spec_max_slots`.
    batch_spec_max_slots: u16 = 1,
    /// Decode wall-time share in basis points (0..9000, default 2500 = 25%).
    decode_share_bps: u16 = 2500,
    max_prefill_chunk_tokens: u32 = 2048,
    /// Prefill chunk cap while other slots are actively decoding (smooths ITL).
    interleave_prefill_chunk_tokens: u32 = 1024,
    /// Minimum decode batch rounds owed after each prefill chunk when decoders exist.
    interleave_decode_rounds: u32 = 1,
    /// Upper bound on consecutive interleaved decode rounds between prefill chunks.
    max_interleave_decode_rounds: u32 = 8,
    /// Small-tail boundary admission threshold (tokens).
    boundary_max_tail: u32 = 1024,
    /// High-priority boundary admission threshold (tokens).
    priority_max_tail: u32 = 8192,
    /// Byte size per KV page (`0` = inherit from `*kv.Ledger`).
    bytes_per_page: u64 = 0,
    /// Total KV + transient memory budget (`0` = derive from `ledger.num_pages * bytes_per_page`).
    memory_budget_bytes: u64 = 0,
    /// Optional soft cap on radix prefix cache residency (`0` = share `memory_budget_bytes`).
    radix_max_bytes: u64 = 0,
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

/// Planned work item carrying a 64-bit `SeqHandle` (`B08`). Does NOT carry `kv_len` as a fact:
/// execution leases derive readable/writable lengths strictly from the shared `Ledger`.
pub const StepItem = extern struct {
    request_id: u64 = 0,
    seq_handle: u64 = 0,
    token_offset: u32 = 0,
    token_count: u32 = 0,
    cache_restore_offset: u32 = 0,
    draft_width: u16 = 0,
    priority: u8 = 1,
    flags: u8 = 0,
    ssm_checkpoint_handle: u64 = 0,

    pub fn seqHandle(self: StepItem) kv.SeqHandle {
        return kv.SeqHandle.fromU64(self.seq_handle);
    }
};

pub const StepPlan = extern struct {
    kind: u8 = @intFromEnum(StepKind.idle),
    item_count: u8 = 0,
    _pad0: [2]u8 = .{ 0, 0 },
    step_id: u32 = 0,
    total_tokens: u32 = 0,
    evicted_pages: u32 = 0,
    evicted_bytes: u64 = 0,
    items: [MAX_BATCH_SIZE]StepItem = @splat(.{}),

    pub fn stepKind(self: *const StepPlan) StepKind {
        return @enumFromInt(self.kind);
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
    enqueued_step: u64,
    held_since_step: ?u64 = null,
};

pub const Scheduler = struct {
    allocator: Allocator,
    ledger: *kv.Ledger,
    cfg: SchedulerConfig,
    bytes_per_page: u64,
    slot_pool: SlotPool,
    radix_cache: RadixPrefixCache,

    pending: std.ArrayListUnmanaged(PendingRequest) = .empty,
    /// Maps active `request_id -> SeqHandle` in O(1) (`B08`).
    active_map: std.AutoHashMapUnmanaged(u64, kv.SeqHandle) = .empty,

    // Memory & fairness state.
    live_reserved_bytes: u64 = 0,
    step_counter: u64 = 0,
    starvation_age_steps: u64 = 32,
    held_drain_steps: u64 = 16,

    // Prefill-decode interleave state.
    owed_decode_rounds: u32 = 0,
    interleave_decode_streak: u32 = 0,
    decode_budget_ns: u64 = 0,
    decode_spent_ns: u64 = 0,

    pub fn init(allocator: Allocator, ledger: *kv.Ledger, cfg: SchedulerConfig) Error!Scheduler {
        const lcfg = ledger.config();
        const eff_bpp: u64 = if (cfg.bytes_per_page == 0) lcfg.bytes_per_page else cfg.bytes_per_page;
        if (cfg.max_batch_size == 0 or cfg.max_batch_size > MAX_BATCH_SIZE or
            cfg.max_batch_size > lcfg.max_slots or
            cfg.max_prefill_chunk_tokens == 0 or cfg.interleave_prefill_chunk_tokens == 0 or
            eff_bpp == 0 or cfg.decode_share_bps > MAX_DECODE_SHARE_BPS)
        {
            return Error.InvalidConfig;
        }

        var slot_pool = SlotPool.init(allocator, ledger, .{
            .max_slots = cfg.max_batch_size,
            .bytes_per_page = eff_bpp,
        }) catch |err| return switch (err) {
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidConfig,
        };
        errdefer slot_pool.deinit();

        const radix_cache = RadixPrefixCache.initWithConfig(
            allocator,
            ledger,
            eff_bpp,
            cfg.radix_max_bytes,
        ) catch |err| return switch (err) {
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidConfig,
        };

        return .{
            .allocator = allocator,
            .ledger = ledger,
            .cfg = cfg,
            .bytes_per_page = eff_bpp,
            .slot_pool = slot_pool,
            .radix_cache = radix_cache,
        };
    }

    pub fn deinit(self: *Scheduler) void {
        for (self.pending.items) |req| {
            self.allocator.free(req.prompt_tokens);
        }
        self.pending.deinit(self.allocator);
        // Teardown active slots first so their radix pins and ledger sequence refs release cleanly.
        while (self.slot_pool.active_count > 0) {
            const handle = self.slot_pool.active_slots[self.slot_pool.active_count - 1];
            self.teardownSlot(handle, false);
        }
        self.active_map.deinit(self.allocator);
        self.radix_cache.deinit();
        self.slot_pool.deinit();
    }

    // ── Memory Budget & Admission Controller ─────────────────────────────────

    pub fn effectiveMemoryBudget(self: *const Scheduler) u64 {
        if (self.cfg.memory_budget_bytes > 0) return self.cfg.memory_budget_bytes;
        return @as(u64, self.ledger.config().num_pages) *| self.bytes_per_page;
    }

    pub fn availableMemoryBytes(self: *const Scheduler) u64 {
        const budget = self.effectiveMemoryBudget();
        const draining_bytes = @as(u64, self.ledger.stats().draining_pages) *| self.bytes_per_page;
        const used = self.live_reserved_bytes +| self.radix_cache.evictableBytes() +| draining_bytes;
        return budget -| used;
    }

    /// Compute the prompt-aware memory admission `Bill` (read-only, zero side effects).
    /// Credits ONLY provably reclaimable cache bytes (excluding both active pinned chains AND
    /// any unpinned prefix this prompt itself will match and pin upon restore).
    pub fn computeBill(
        self: *const Scheduler,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        skip_prefix_cache: bool,
        transient_extra_bytes: u64,
    ) Bill {
        const total_tokens: u32 = @intCast(@min(prompt_tokens.len + @as(usize, max_new_tokens), std.math.maxInt(u32)));
        const total_pages = self.slot_pool.pagesForTokens(total_tokens);
        const peek = if (skip_prefix_cache) radix_mod.PeekResult{} else self.radix_cache.peekPrefix(prompt_tokens);
        const new_pages = total_pages -| peek.matched_pages;
        const needed = (@as(u64, new_pages) *| self.bytes_per_page) +| transient_extra_bytes;
        const evictable = self.radix_cache.evictableBytes();
        const reclaimable = if (skip_prefix_cache)
            self.radix_cache.reclaimableBytes()
        else
            self.radix_cache.reclaimableBytesFor(prompt_tokens);
        const chunk: u64 = if (self.slot_pool.decoding_count > 0)
            @min(self.cfg.max_prefill_chunk_tokens, self.cfg.interleave_prefill_chunk_tokens)
        else
            self.cfg.max_prefill_chunk_tokens;

        return .{
            .needed = needed,
            .available = self.availableMemoryBytes(),
            .evictable = evictable,
            .reclaimable = reclaimable,
            .chunk = chunk,
        };
    }

    /// Evaluate admission verdict for a candidate request using `Bill.fits()` / `Bill.fitsAfterEviction()`.
    pub fn checkAdmission(
        self: *const Scheduler,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        skip_prefix_cache: bool,
        transient_extra_bytes: u64,
        out_bill: ?*Bill,
    ) AdmissionVerdict {
        const bill = self.computeBill(prompt_tokens, max_new_tokens, skip_prefix_cache, transient_extra_bytes);
        if (out_bill) |b| b.* = bill;
        if (bill.fits()) return .admit;
        if (bill.fitsAfterEviction()) return .evict_and_admit;
        if (bill.needed > self.effectiveMemoryBudget()) return .refuse;
        if (self.slot_pool.active_count > 0 or self.ledger.stats().ending_slots > 0) return .hold_for_memory;
        return .refuse;
    }

    /// Evict at least `want_bytes` from `radix_cache`, releasing ledger radix refs directly (`B11`).
    pub fn evictFromCache(self: *Scheduler, want_bytes: u64) radix_mod.TrimResult {
        return self.radix_cache.trimSummary(want_bytes) catch .{};
    }

    /// Trim excess cache residency above `radix_max_bytes` (if configured).
    fn enforceRadixCap(self: *Scheduler) radix_mod.TrimResult {
        const over = self.radix_cache.overBudgetBytes();
        if (over == 0) return .{};
        return self.evictFromCache(over);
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
            .enqueued_step = self.step_counter,
        }) catch return Error.OutOfMemory;
    }

    /// Cancel a pending or active request cleanly (idempotent: returns `false` if unknown).
    /// Active requests with open leases transition to `.ending` (pages `.draining`) in the ledger
    /// until their in-flight lease completes (`B07`).
    pub fn cancel(self: *Scheduler, request_id: u64) bool {
        for (self.pending.items, 0..) |req, idx| {
            if (req.request_id == request_id) {
                self.allocator.free(req.prompt_tokens);
                _ = self.pending.orderedRemove(idx);
                return true;
            }
        }
        const kv_entry = self.active_map.fetchRemove(request_id) orelse return false;
        self.teardownSlot(kv_entry.value, false);
        return true;
    }

    /// Unpin prefix chain, release reservation, and end the sequence in the shared ledger.
    fn teardownSlot(self: *Scheduler, handle: kv.SeqHandle, commit_prefix: bool) void {
        const s = self.slot_pool.get(handle) catch return;
        if (commit_prefix and (s.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) == 0) {
            const state = self.ledger.seqState(handle) catch .failed;
            const open_leases = self.ledger.seqOpenLeaseCount(handle) catch 1;
            if (state == .live and open_leases == 0) {
                const max_keep = s.prompt_len +| s.generated_tokens;
                self.commitSlotPrefixToCache(handle, max_keep);
            }
        }
        if (s.prefix_leaf_node != 0) {
            self.radix_cache.unpinChain(s.prefix_leaf_node);
            s.prefix_leaf_node = 0;
        }
        self.live_reserved_bytes -|= s.reserved_bytes;
        s.reserved_bytes = 0;
        _ = self.slot_pool.releaseImmediate(handle) catch {};
        _ = self.enforceRadixCap();
    }

    /// Commit full ledger-committed pages under `min(max_tokens, ledger.seqLen(handle))` into
    /// `radix_cache` (`B03`, `B11`), retaining ledger `radix_refs` and moving the slot's pin.
    fn commitSlotPrefixToCache(self: *Scheduler, handle: kv.SeqHandle, max_tokens: u32) void {
        const s = self.slot_pool.get(handle) catch return;
        const ledger_len = self.ledger.seqLen(handle) catch return;
        const ps = self.ledger.config().page_size;
        const usable = @min(max_tokens, ledger_len);
        const full_pages = usable / ps;
        if (full_pages == 0) return;

        const full_tokens = full_pages * ps;
        const exact_ssm = s.ssmHandleAt(full_tokens);

        const ins = self.radix_cache.insertFromSeq(handle, full_tokens, exact_ssm) catch return;

        if (ins.inserted_pages > 0) {
            const shift_bytes = @min(s.reserved_bytes, ins.inserted_bytes);
            s.reserved_bytes -= shift_bytes;
            self.live_reserved_bytes -|= shift_bytes;
        }

        if (ins.leaf_node != 0 and ins.leaf_node != s.prefix_leaf_node) {
            self.radix_cache.pinChain(ins.leaf_node);
            if (s.prefix_leaf_node != 0) {
                self.radix_cache.unpinChain(s.prefix_leaf_node);
            }
            s.prefix_leaf_node = ins.leaf_node;
        }
    }

    // ── Admission Scheduling (Fairness, Priority, Exclusivity, Boundary) ─────

    fn hasActiveExclusive(self: *const Scheduler) bool {
        for (self.slot_pool.activeSlots()) |handle| {
            const s = self.slot_pool.getConst(handle) catch continue;
            if ((s.flags & SUBMIT_FLAG_EXCLUSIVE) != 0) return true;
        }
        return false;
    }

    fn effectivePriorityScore(self: *const Scheduler, req: *const PendingRequest) u8 {
        const base: u8 = @intFromEnum(req.priority);
        const age = self.step_counter -| req.enqueued_step;
        if (age >= self.starvation_age_steps) {
            return 3;
        }
        return base;
    }

    fn uncachedTailFor(self: *const Scheduler, req: *const PendingRequest) u32 {
        const total: u32 = @intCast(req.prompt_tokens.len);
        if ((req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0) return total;
        const peek = self.radix_cache.peekPrefix(req.prompt_tokens);
        return total -| peek.matched_tokens;
    }

    fn isBoundaryCandidate(self: *const Scheduler, req: *const PendingRequest) bool {
        if (self.slot_pool.prefilling_count == 0) return false;
        if ((req.flags & SUBMIT_FLAG_EXCLUSIVE) != 0) return false;
        const tail = self.uncachedTailFor(req);
        if (tail <= self.cfg.boundary_max_tail) return true;
        return req.priority == .high and tail <= self.cfg.priority_max_tail;
    }

    /// Admit eligible pending requests into free ledger slots, respecting priority, anti-starvation,
    /// exclusive single-flight, restore-before-evict (`B04`), and memory admission (`Bill`).
    fn admitPending(self: *Scheduler, evicted_pages: *u32, evicted_bytes: *u64) Error!void {
        const ps = self.ledger.config().page_size;
        while (self.pending.items.len > 0 and self.slot_pool.freeSlotCount() > 0) {
            var drain_idx: ?usize = null;
            for (self.pending.items, 0..) |*req, idx| {
                if (req.held_since_step) |hs| {
                    if (self.step_counter -| hs >= self.held_drain_steps) {
                        drain_idx = idx;
                        break;
                    }
                }
            }

            const active_excl = self.hasActiveExclusive();
            var best_idx: ?usize = null;
            var best_boundary: bool = false;
            var best_score: u8 = 0;
            var best_enq: u64 = std.math.maxInt(u64);
            var best_bill: Bill = .{};

            const scan_start: usize = if (drain_idx) |di| di else 0;
            const scan_end: usize = if (drain_idx) |di| di + 1 else self.pending.items.len;

            for (self.pending.items[scan_start..scan_end], scan_start..) |*req, idx| {
                const is_excl = (req.flags & SUBMIT_FLAG_EXCLUSIVE) != 0;
                if (is_excl and active_excl) continue;

                const skip_cache = (req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;
                const bill = self.computeBill(
                    req.prompt_tokens,
                    req.max_new_tokens,
                    skip_cache,
                    req.transient_extra_bytes,
                );
                if (!bill.fits() and !bill.fitsAfterEviction()) {
                    if (req.held_since_step == null) {
                        req.held_since_step = self.step_counter;
                    }
                    continue;
                }

                const peek = if (skip_cache) radix_mod.PeekResult{} else self.radix_cache.peekPrefix(req.prompt_tokens);
                const prompt_new_pages = self.slot_pool.pagesForTokens(@intCast(req.prompt_tokens.len)) -| peek.matched_pages;
                const reclaim_pages: u32 = @intCast(@min(bill.reclaimable / self.bytes_per_page, std.math.maxInt(u32)));
                if (self.slot_pool.freePageCount() +| reclaim_pages < prompt_new_pages) {
                    if (req.held_since_step == null) {
                        req.held_since_step = self.step_counter;
                    }
                    continue;
                }

                const score = self.effectivePriorityScore(req);
                const boundary = self.isBoundaryCandidate(req);

                const better = if (best_idx == null)
                    true
                else if (boundary != best_boundary)
                    boundary
                else if (score != best_score)
                    score > best_score
                else
                    req.enqueued_step < best_enq;

                if (better) {
                    best_idx = idx;
                    best_boundary = boundary;
                    best_score = score;
                    best_enq = req.enqueued_step;
                    best_bill = bill;
                }
            }

            const chosen_idx = best_idx orelse break;
            const req = self.pending.items[chosen_idx];
            const skip_cache = (req.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) != 0;

            // Step A: Match & pin this request's own prefix FIRST (restore-before-evict, B04).
            var pinned_leaf: u32 = 0;
            var matched_ssm: u64 = 0;
            var matched_pages_owned: ?[]u32 = null;
            defer if (matched_pages_owned) |buf| self.allocator.free(buf);
            var matched_page_count: usize = 0;

            if (!skip_cache) {
                const max_pages = req.prompt_tokens.len / ps;
                if (max_pages > 0) {
                    const matched_buf = self.allocator.alloc(u32, max_pages) catch return Error.OutOfMemory;
                    matched_pages_owned = matched_buf;

                    const m = self.radix_cache.matchPrefix(req.prompt_tokens, matched_buf);
                    if (m.matched_pages > 0) {
                        pinned_leaf = self.radix_cache.pinMatch(m) catch 0;
                        if (pinned_leaf != 0) {
                            matched_page_count = m.matched_pages;
                            matched_ssm = m.ssm_checkpoint_id;
                        }
                    }
                }
            }
            errdefer if (pinned_leaf != 0) self.radix_cache.unpinChain(pinned_leaf);

            // Step B: Evict ONLY unpinned reclaimable cache bytes needed for memory & physical pages.
            if (!best_bill.fits()) {
                const deficit = best_bill.needed - best_bill.available;
                const trim_res = self.evictFromCache(deficit);
                evicted_pages.* += trim_res.freed_pages;
                evicted_bytes.* += trim_res.freed_bytes;
                if (best_bill.needed > self.availableMemoryBytes()) {
                    if (pinned_leaf != 0) {
                        self.radix_cache.unpinChain(pinned_leaf);
                        pinned_leaf = 0;
                    }
                    self.pending.items[chosen_idx].held_since_step = self.step_counter;
                    break;
                }
            }

            const prompt_new_pages = self.slot_pool.pagesForTokens(@intCast(req.prompt_tokens.len)) -| @as(u32, @intCast(matched_page_count));
            if (self.slot_pool.freePageCount() < prompt_new_pages) {
                const page_deficit = prompt_new_pages - self.slot_pool.freePageCount();
                const trim_res = self.evictFromCache(@as(u64, page_deficit) * self.bytes_per_page);
                evicted_pages.* += trim_res.freed_pages;
                evicted_bytes.* += trim_res.freed_bytes;
                if (self.slot_pool.freePageCount() < prompt_new_pages) {
                    if (pinned_leaf != 0) {
                        self.radix_cache.unpinChain(pinned_leaf);
                        pinned_leaf = 0;
                    }
                    self.pending.items[chosen_idx].held_since_step = self.step_counter;
                    break;
                }
            }

            // Step C: Open sequence in ledger via `slot_pool` and attach token-verified prefix pages.
            const handle = self.slot_pool.acquire(
                req.request_id,
                req.prompt_tokens,
                req.max_new_tokens,
                @intFromEnum(req.priority),
                req.flags,
            ) catch |err| switch (err) {
                error.WrongThread => return Error.WrongThread,
                error.OutOfMemory => return Error.OutOfMemory,
                else => {
                    if (pinned_leaf != 0) self.radix_cache.unpinChain(pinned_leaf);
                    break;
                },
            };

            var attached_tokens: u32 = 0;
            if (pinned_leaf != 0 and matched_page_count > 0) {
                const mbuf = matched_pages_owned.?;
                attached_tokens = self.slot_pool.attachPrefixPages(
                    handle,
                    mbuf[0..matched_page_count],
                    pinned_leaf,
                    matched_ssm,
                ) catch |err| {
                    _ = self.slot_pool.releaseImmediate(handle) catch {};
                    return switch (err) {
                        error.WrongThread => Error.WrongThread,
                        else => Error.OutOfMemory,
                    };
                };
                if (attached_tokens > 0) {
                    pinned_leaf = 0; // Ownership transferred to slot.
                } else {
                    self.radix_cache.unpinChain(pinned_leaf);
                    pinned_leaf = 0;
                }
            }

            // Step D: Record reservation, map request_id -> SeqHandle, and transition 100%-cached
            // prompts straight to `.decoding`.
            const s = self.slot_pool.get(handle) catch unreachable;
            s.enqueued_step = req.enqueued_step;
            s.reserved_bytes = best_bill.needed;
            self.live_reserved_bytes += best_bill.needed;

            self.active_map.put(self.allocator, req.request_id, handle) catch {
                self.teardownSlot(handle, false);
                return Error.OutOfMemory;
            };

            if (attached_tokens >= s.prompt_len) {
                self.slot_pool.transition(handle, .decoding) catch {};
            }

            self.allocator.free(req.prompt_tokens);
            _ = self.pending.orderedRemove(chosen_idx);
        }
    }

    // ── Wall-Time Interleave Feedback ────────────────────────────────────────

    pub fn recordStepDuration(self: *Scheduler, kind: StepKind, elapsed_ns: u64) void {
        if (elapsed_ns == 0) return;
        switch (kind) {
            .prefill_chunk => {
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
            },
            .idle => {},
        }
    }

    fn shouldInterleaveDecode(self: *const Scheduler) bool {
        if (self.slot_pool.decoding_count == 0) return false;
        if (self.owed_decode_rounds > 0) return true;
        if (self.decode_budget_ns > 0 and
            self.decode_spent_ns < self.decode_budget_ns and
            self.interleave_decode_streak < self.cfg.max_interleave_decode_rounds)
        {
            return true;
        }
        return false;
    }

    /// Consult `Ledger.planBind` for a formed plan and pre-evict reclaimable radix pages if
    /// free ledger pages do not yet cover `new_pages` (including COW targets, `B02`/`B05`).
    fn ensurePagesForPlan(self: *Scheduler, plan: *StepPlan) void {
        if (plan.item_count == 0) return;
        var bind_items: [MAX_BATCH_SIZE]kv.BindItem = undefined;
        for (plan.slice(), 0..) |item, i| {
            bind_items[i] = .{
                .seq = item.seqHandle(),
                .append = item.token_count,
                .tokens = &.{},
            };
        }
        const bp = self.ledger.planBind(bind_items[0..plan.item_count], .{}, null) catch return;
        if (bp.fits_free_pages) return;
        const free_now = self.ledger.stats().free_pages;
        if (bp.new_pages > free_now) {
            const deficit = bp.new_pages - free_now;
            const trim_res = self.evictFromCache(@as(u64, deficit) * self.bytes_per_page);
            plan.evicted_pages += trim_res.freed_pages;
            plan.evicted_bytes += trim_res.freed_bytes;
        }
    }

    // ── B=1..64 Pooled Step Planner ──────────────────────────────────────────

    /// Admit eligible pending requests, form the next deterministic `StepPlan`, and pre-evict
    /// any reclaimable radix pages needed so the executor's `Ledger.bind` succeeds (`B02`).
    pub fn planNextStep(self: *Scheduler) Error!StepPlan {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        self.step_counter += 1;

        var plan: StepPlan = .{
            .step_id = @intCast(@min(self.step_counter, std.math.maxInt(u32))),
        };

        try self.admitPending(&plan.evicted_pages, &plan.evicted_bytes);

        const has_prefill = self.slot_pool.prefilling_count > 0;
        const has_decode = self.slot_pool.decoding_count > 0;

        if (!has_prefill and !has_decode) {
            plan.kind = @intFromEnum(StepKind.idle);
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
            self.fillPrefillChunkPlan(&plan, has_decode);
        }

        self.ensurePagesForPlan(&plan);
        return plan;
    }

    fn fillPrefillChunkPlan(self: *const Scheduler, plan: *StepPlan, decoders_active: bool) void {
        plan.kind = @intFromEnum(StepKind.prefill_chunk);

        const pre_handles = self.slot_pool.prefillingSlots();
        const count = @min(pre_handles.len, MAX_BATCH_SIZE);
        if (count == 0) {
            plan.kind = @intFromEnum(StepKind.idle);
            return;
        }

        var ordered: [MAX_BATCH_SIZE]kv.SeqHandle = undefined;
        @memcpy(ordered[0..count], pre_handles[0..count]);

        const SortCtx = struct {
            pool: *const SlotPool,
            boundary_max_tail: u32,
            priority_max_tail: u32,
            fn isSmall(ctx: @This(), s: *const Slot) bool {
                const rem = s.remainingPrefill();
                if (rem <= ctx.boundary_max_tail) return true;
                return s.priority >= @intFromEnum(Priority.high) and rem <= ctx.priority_max_tail;
            }
            fn lessThan(ctx: @This(), a: kv.SeqHandle, b: kv.SeqHandle) bool {
                const sa = &ctx.pool.slots[a.slot];
                const sb = &ctx.pool.slots[b.slot];
                if (sa.priority != sb.priority) return sa.priority > sb.priority;
                const a_small = ctx.isSmall(sa);
                const b_small = ctx.isSmall(sb);
                if (a_small != b_small) return a_small;
                if (sa.enqueued_step != sb.enqueued_step) return sa.enqueued_step < sb.enqueued_step;
                return a.slot < b.slot;
            }
        };
        std.sort.insertion(kv.SeqHandle, ordered[0..count], SortCtx{
            .pool = &self.slot_pool,
            .boundary_max_tail = self.cfg.boundary_max_tail,
            .priority_max_tail = self.cfg.priority_max_tail,
        }, SortCtx.lessThan);

        var budget: u32 = if (decoders_active)
            @min(self.cfg.max_prefill_chunk_tokens, self.cfg.interleave_prefill_chunk_tokens)
        else
            self.cfg.max_prefill_chunk_tokens;

        var item_idx: usize = 0;
        var total_toks: u32 = 0;
        for (ordered[0..count]) |h| {
            if (budget == 0 or item_idx >= self.cfg.max_batch_size) break;
            if ((self.ledger.seqState(h) catch .failed) != .live) continue;
            const s = &self.slot_pool.slots[h.slot];
            const rem = s.remainingPrefill();
            if (rem == 0) continue;
            const take = @min(rem, budget);

            var flags: u8 = 0;
            if (s.cached_prefix_tokens > 0) flags |= STEP_ITEM_FLAG_PREFIX_RESTORED;
            if (take == rem) flags |= STEP_ITEM_FLAG_LAST_PREFILL_CHUNK;
            if ((s.flags & SUBMIT_FLAG_SPECULATIVE) != 0) flags |= STEP_ITEM_FLAG_SPECULATIVE;

            plan.items[item_idx] = .{
                .request_id = s.request_id,
                .seq_handle = h.toU64(),
                .token_offset = s.prefilled_tokens,
                .token_count = take,
                .cache_restore_offset = s.cached_prefix_tokens,
                .draft_width = 0,
                .priority = s.priority,
                .flags = flags,
                .ssm_checkpoint_handle = s.ssm_state_handle,
            };
            item_idx += 1;
            budget -= take;
            total_toks += take;
        }

        plan.item_count = @intCast(item_idx);
        plan.total_tokens = total_toks;
        if (item_idx == 0) plan.kind = @intFromEnum(StepKind.idle);
    }

    fn fillDecodeBatchPlan(self: *const Scheduler, plan: *StepPlan) void {
        plan.kind = @intFromEnum(StepKind.decode_batch);

        const dec_handles = self.slot_pool.decodingSlots();
        const count = @min(dec_handles.len, @min(self.cfg.max_batch_size, MAX_BATCH_SIZE));
        if (count == 0) {
            plan.kind = @intFromEnum(StepKind.idle);
            return;
        }

        var ordered: [MAX_BATCH_SIZE]kv.SeqHandle = undefined;
        @memcpy(ordered[0..count], dec_handles[0..count]);

        // Deterministic ascending `slot` index order for bit-for-bit reproducible batched forwards.
        const asc = struct {
            fn lessThan(_: void, a: kv.SeqHandle, b: kv.SeqHandle) bool {
                return a.slot < b.slot;
            }
        };
        std.sort.insertion(kv.SeqHandle, ordered[0..count], {}, asc.lessThan);

        const batch_allows_spec = count <= self.cfg.batch_spec_max_slots;
        var item_idx: usize = 0;
        var total_toks: u32 = 0;

        for (ordered[0..count]) |h| {
            if ((self.ledger.seqState(h) catch .failed) != .live) continue;
            const cur_len = self.ledger.seqLen(h) catch continue;
            const s = &self.slot_pool.slots[h.slot];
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

            plan.items[item_idx] = .{
                .request_id = s.request_id,
                .seq_handle = h.toU64(),
                .token_offset = cur_len,
                .token_count = tok_count,
                .cache_restore_offset = s.cached_prefix_tokens,
                .draft_width = draft_w,
                .priority = s.priority,
                .flags = flags,
                .ssm_checkpoint_handle = s.ssm_state_handle,
            };
            item_idx += 1;
            total_toks += tok_count;
        }

        plan.item_count = @intCast(item_idx);
        plan.total_tokens = total_toks;
        if (item_idx == 0) plan.kind = @intFromEnum(StepKind.idle);
    }

    // ── Execution Commits & Speculative Rollback ─────────────────────────────

    /// Commit `tokens_processed` of prefill progress for `request_id` after the executor bound
    /// and completed its ledger lease (`B02`). Never allocates pages; verifies `ledger.seqLen`.
    pub fn commitPrefill(self: *Scheduler, request_id: u64, tokens_processed: u32, ssm_handle: u64) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const handle = self.active_map.get(request_id) orelse return Error.RequestNotFound;
        const s = self.slot_pool.get(handle) catch return Error.StaleHandle;
        if (s.phase != .prefilling) return Error.InvalidPhase;

        self.slot_pool.advancePrefill(handle, tokens_processed, ssm_handle) catch |err| return switch (err) {
            error.StaleHandle => Error.StaleHandle,
            error.WrongThread => Error.WrongThread,
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidPhase,
        };

        if (s.prefilled_tokens >= s.prompt_len) {
            if ((s.flags & SUBMIT_FLAG_SKIP_PREFIX_CACHE) == 0 and
                (self.ledger.seqOpenLeaseCount(handle) catch 1) == 0)
            {
                self.commitSlotPrefixToCache(handle, s.prompt_len);
            }
            self.slot_pool.transition(handle, .decoding) catch return Error.InvalidPhase;
            _ = self.enforceRadixCap();
        }
    }

    /// Commit accepted decode tokens for `request_id` after the decode lease completes.
    /// Never allocates pages (`B02`) and donates ONLY full pages under `ledger.seqLen(handle)`
    /// into `radix_cache` on completion (`B03`, so an unwritten EOS token never enters the cache).
    pub fn commitDecode(
        self: *Scheduler,
        request_id: u64,
        accepted_tokens: []const i32,
        hit_eos: bool,
        ssm_handle: u64,
    ) Error!bool {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const handle = self.active_map.get(request_id) orelse return Error.RequestNotFound;
        const s = self.slot_pool.get(handle) catch return Error.StaleHandle;
        if (s.phase != .decoding) return Error.InvalidPhase;

        self.slot_pool.appendDecodedTokens(handle, accepted_tokens, ssm_handle) catch |err| return switch (err) {
            error.StaleHandle => Error.StaleHandle,
            error.WrongThread => Error.WrongThread,
            error.OutOfMemory => Error.OutOfMemory,
            else => Error.InvalidPhase,
        };

        if (hit_eos or s.generated_tokens >= s.max_new_tokens) {
            _ = self.active_map.remove(request_id);
            self.teardownSlot(handle, true);
            return true;
        }
        return false;
    }

    /// Rewind `rejected_tokens` from an active `.decoding` slot via `Ledger.rewind` (`B05`, `B06`).
    pub fn rollbackSpeculative(self: *Scheduler, request_id: u64, rejected_tokens: u32) Error!RollbackResult {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const handle = self.active_map.get(request_id) orelse return Error.RequestNotFound;
        return self.slot_pool.rewindSpeculative(handle, rejected_tokens) catch |err| return switch (err) {
            error.StaleHandle => Error.StaleHandle,
            error.ActiveLease => Error.ActiveLease,
            error.InvalidTransition, error.InvalidState => Error.InvalidPhase,
            error.WrongThread => Error.WrongThread,
            else => Error.InvalidRequest,
        };
    }

    /// Shrink-only rewind of an active slot to `target_kv_len` via `Ledger.rewind` (`B05`, `E02`).
    pub fn rollbackTo(self: *Scheduler, request_id: u64, target_kv_len: u32) Error!RollbackResult {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const handle = self.active_map.get(request_id) orelse return Error.RequestNotFound;
        return self.slot_pool.rollbackTo(handle, target_kv_len) catch |err| return switch (err) {
            error.StaleHandle => Error.StaleHandle,
            error.ActiveLease => Error.ActiveLease,
            error.InvalidTransition, error.InvalidState => Error.InvalidPhase,
            error.WrongThread => Error.WrongThread,
            else => Error.InvalidRequest,
        };
    }

    // ── Introspection ────────────────────────────────────────────────────────

    pub fn slotForRequest(self: *const Scheduler, request_id: u64) ?kv.SeqHandle {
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
