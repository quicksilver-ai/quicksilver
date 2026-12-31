// SPDX-License-Identifier: Apache-2.0

//! `SlotPool` — Continuous Batching Slot Pool backed by a shared `*quickcache.Ledger`.
//!
//! Manages request slots for `B=1..64` (or configurable) continuous batching with:
//! - Generation-tagged `qslifecycle.Handle`s backed by a growable `SlotTable(Slot)`: releasing a
//!   slot ends its generation, so a stale handle is always refused with `Error.StaleHandle` even
//!   after the underlying slot index is reused (#406). Retiring a slot at `maxInt(u32)` permanently
//!   retires that table index and grows the table without reducing `max_slots` live capacity.
//! - Strict slot lifecycle state machine: `free -> prefilling -> decoding -> finishing -> free`
//!   (plus `prefilling -> finishing` on cancellation or 0-token completion).
//! - Single-owner KV & recurrent state validity (#409 Step 3, #225): all KV sequence lengths,
//!   physical page tables, page refcounts, and SSM/GDN checkpoints live exclusively in the shared
//!   `*quickcache.Ledger` (no duplicate `kv_len`, `kv_pages`, page allocator, or `ssm_checkpoints`
//!   on `Slot` or `SlotPool`).
//! - Owner-thread enforcement (`B09`): every mutator checks `ledger.checkOwnerThread()`.
//! - Failure-safe teardown (`B08`): `release` ends the sequence in `ledger` BEFORE removing or
//!   retiring slot state and propagates ledger errors without swallowing them.
//! - O(1) dense active-slot compaction (`activeSlots`, `prefillingSlots`, `decodingSlots`) via
//!   index-tracked swap-remove storing full `Handle`s so `B=1..64` batched forwards pack cleanly.

const std = @import("std");
const lifecycle = @import("qslifecycle");
const quickcache = @import("quickcache");
const restore_point = quickcache.restore_point;

const Allocator = std.mem.Allocator;
pub const Handle = lifecycle.Handle;
const SlotTable = lifecycle.SlotTable;
pub const StateKinds = restore_point.StateKinds;
pub const Ledger = quickcache.Ledger;
pub const SeqHandle = quickcache.SeqHandle;

pub const INVALID_POS: u16 = std.math.maxInt(u16);
const DEFAULT_HOST_QUEUE_ID: u64 = 1;

pub const Error = error{
    InvalidConfig,
    StaleHandle,
    InvalidPage,
    InvalidTransition,
    PoolExhausted,
    OutOfKvPages,
    InvalidRollback,
    DoubleFree,
    WrongThread,
    ActiveLease,
    DuplicateStateHandle,
    /// A pool with its own ledger has no call that gives a state handle back.
    StateHandleUnsupported,
    OutOfMemory,
};

pub const SlotPhase = enum(u8) {
    free = 0,
    prefilling = 1,
    decoding = 2,
    finishing = 3,
};

pub const SsmCheckpoint = restore_point.RecurrentCheckpoint;

pub const RollbackResult = extern struct {
    new_kv_len: u32 = 0,
    rewound_tokens: u32 = 0,
    freed_pages: u32 = 0,
    checkpoint_pos: u32 = 0,
    restored_ssm_handle: u64 = 0,
};

pub const SlotInfo = extern struct {
    slot_handle: Handle = Handle.invalid,
    request_id: u64 = 0,
    ssm_state_handle: u64 = 0,
    prompt_len: u32 = 0,
    prefilled_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    max_new_tokens: u32 = 0,
    kv_len: u32 = 0,
    kv_page_count: u32 = 0,
    phase: u8 = 0,
    priority: u8 = 1,
    _pad0: [6]u8 = .{ 0, 0, 0, 0, 0, 0 },
};

pub const SlotPoolStats = extern struct {
    max_slots: u32 = 0,
    active_slots: u32 = 0,
    prefilling_slots: u32 = 0,
    decoding_slots: u32 = 0,
    total_pages: u32 = 0,
    free_pages: u32 = 0,
    page_size: u32 = 0,
    _pad0: u32 = 0,
};

pub const Slot = struct {
    handle: Handle = Handle.invalid,
    /// Authoritative sequence handle inside the shared `*quickcache.Ledger`.
    seq: SeqHandle = SeqHandle.invalid,
    request_id: u64 = 0,
    phase: SlotPhase = .free,
    priority: u8 = 1,
    flags: u8 = 0,
    prompt_len: u32 = 0,
    prefilled_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    max_new_tokens: u32 = 0,
    cached_prefix_tokens: u32 = 0,
    shared_prefix_pages: u32 = 0,
    /// The tokens before this position can be in the prefix cache, so `rollbackTo` refuses to go below it.
    rollback_floor: u32 = 0,
    /// Per-holder radix pin handle owned by this slot (`Handle.invalid` when unpinned).
    prefix_pin: Handle = Handle.invalid,
    reserved_bytes: u64 = 0,
    /// The place of the request in the order of arrival, and the step in which it last went first (see `Scheduler.goesBefore`).
    arrival: u64 = 0,
    waiting_since_step: u64 = 0,
    /// When `Scheduler` admitted the request, and the memory of the whole request without credit for cached pages.
    admitted_step: u64 = 0,
    full_bytes: u64 = 0,
    /// Dense indices into `SlotPool`'s O(1) compacted arrays.
    active_pos: u16 = INVALID_POS,
    phase_pos: u16 = INVALID_POS,

    /// Request token buffer (full prompt tokens followed by accepted generated tokens).
    /// Committed KV length, physical pages, and recurrent checkpoints live solely in `Ledger`.
    tokens: std.ArrayListUnmanaged(i32) = .empty,

    pub fn remainingPrefill(self: *const Slot) u32 {
        return self.prompt_len -| self.prefilled_tokens;
    }

    pub fn remainingDecode(self: *const Slot) u32 {
        return self.max_new_tokens -| self.generated_tokens;
    }

    pub fn tokenHistory(self: *const Slot) []const i32 {
        return self.tokens.items;
    }

    fn deinitBuffers(self: *Slot, allocator: Allocator) void {
        self.tokens.deinit(allocator);
    }
};

pub const SlotPoolConfig = struct {
    max_slots: u16 = 64,
    total_pages: u32 = 4096,
    page_size: u32 = 16,
    /// Physical bytes per KV page (required; no hardcoded default, #306 P60).
    bytes_per_page: u64,
    /// Declared model state kinds (required; no default, #1023).
    state_kinds: StateKinds,
};

fn mapLedgerErr(err: quickcache.Error) Error {
    return switch (err) {
        error.InvalidConfig, error.InvalidArgument, error.TokenMismatch, error.SequenceTooLong => Error.InvalidConfig,
        error.StaleHandle => Error.StaleHandle,
        error.InvalidPage => Error.InvalidPage,
        error.InvalidState, error.InvalidLease, error.DuplicateSequence, error.WrongQueue => Error.InvalidTransition,
        error.ActiveLease => Error.ActiveLease,
        error.DuplicateStateHandle => Error.DuplicateStateHandle,
        error.PoolExhausted => Error.PoolExhausted,
        error.OutOfPages => Error.OutOfKvPages,
        error.InvalidRewind => Error.InvalidRollback,
        error.WrongThread => Error.WrongThread,
        error.OutOfMemory => Error.OutOfMemory,
    };
}

pub const SlotPool = struct {
    allocator: Allocator,
    cfg: SlotPoolConfig,
    /// Single authoritative host KV/recurrent ledger (owned when created via `init`,
    /// borrowed when created via `initWithLedger`).
    ledger: *Ledger,
    owns_ledger: bool,
    /// True ONLY when this pool (or its owning standalone `Scheduler.init`) owns an internal
    /// host-only `Ledger`; false on any externally borrowed shared ledger (`initWithLedger`),
    /// where only the GPU executor may bind/commit KV writes.
    allow_host_commit: bool,
    slots: SlotTable(Slot) = .{},

    // O(1) dense compacted active/phase slot handle arrays (bounded by `cfg.max_slots`).
    active_slots: []Handle,
    active_count: usize = 0,
    prefilling_slots: []Handle,
    prefilling_count: usize = 0,
    decoding_slots: []Handle,
    decoding_count: usize = 0,

    pub fn init(allocator: Allocator, cfg: SlotPoolConfig) Error!SlotPool {
        if (cfg.max_slots == 0 or cfg.max_slots >= INVALID_POS or
            cfg.total_pages == 0 or cfg.page_size == 0 or cfg.bytes_per_page == 0 or
            !cfg.state_kinds.isValid())
        {
            return Error.InvalidConfig;
        }

        const owned_ledger = allocator.create(Ledger) catch return Error.OutOfMemory;
        errdefer allocator.destroy(owned_ledger);

        owned_ledger.* = Ledger.init(allocator, .{
            .max_slots = cfg.max_slots,
            .num_pages = cfg.total_pages,
            .page_size = cfg.page_size,
            .bytes_per_page = cfg.bytes_per_page,
            .state_kinds = cfg.state_kinds,
        }) catch |err| return mapLedgerErr(err);
        errdefer owned_ledger.deinit();

        var pool = try initWithLedger(allocator, cfg, owned_ledger);
        pool.owns_ledger = true;
        pool.allow_host_commit = true;
        return pool;
    }

    /// Initialize a `SlotPool` borrowing an externally owned `*quickcache.Ledger` (`#409` Step 3).
    /// Refuses any configuration drift against `ledger.config()` (`Error.InvalidConfig`) and
    /// checks owner-thread affinity (`Error.WrongThread`).
    pub fn initWithLedger(allocator: Allocator, cfg: SlotPoolConfig, ledger: *Ledger) Error!SlotPool {
        if (cfg.max_slots == 0 or cfg.max_slots >= INVALID_POS or
            cfg.total_pages == 0 or cfg.page_size == 0 or cfg.bytes_per_page == 0 or
            !cfg.state_kinds.isValid())
        {
            return Error.InvalidConfig;
        }
        ledger.checkOwnerThread() catch return Error.WrongThread;
        const lcfg = ledger.config();
        if (cfg.max_slots > lcfg.max_slots or
            cfg.total_pages != lcfg.num_pages or
            cfg.page_size != lcfg.page_size or
            cfg.bytes_per_page != lcfg.bytes_per_page or
            cfg.state_kinds != lcfg.state_kinds)
        {
            return Error.InvalidConfig;
        }

        const n_slots: usize = cfg.max_slots;
        const active_slots = allocator.alloc(Handle, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(active_slots);
        const prefilling_slots = allocator.alloc(Handle, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(prefilling_slots);
        const decoding_slots = allocator.alloc(Handle, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(decoding_slots);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .ledger = ledger,
            .owns_ledger = false,
            .allow_host_commit = false,
            .active_slots = active_slots,
            .prefilling_slots = prefilling_slots,
            .decoding_slots = decoding_slots,
        };
    }

    pub fn deinit(self: *SlotPool) void {
        var it = self.slots.liveIterator();
        while (it.next()) |entry| {
            if (entry.value.seq.isValid()) {
                _ = self.ledger.end(entry.value.seq, 0, null) catch {};
            }
            entry.value.deinitBuffers(self.allocator);
        }
        self.slots.deinit(self.allocator);
        self.allocator.free(self.active_slots);
        self.allocator.free(self.prefilling_slots);
        self.allocator.free(self.decoding_slots);
        if (self.owns_ledger) {
            self.ledger.deinit();
            self.allocator.destroy(self.ledger);
        }
    }

    // ── Authoritative Ledger-Backed KV & Page Readers ────────────────────────

    pub fn seqHandle(self: *const SlotPool, handle: Handle) Error!SeqHandle {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        return s.seq;
    }

    pub fn kvLen(self: *const SlotPool, handle: Handle) Error!u32 {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        return self.ledger.seqLen(s.seq) catch |err| return mapLedgerErr(err);
    }

    pub fn pageTable(self: *const SlotPool, handle: Handle) Error![]const u32 {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        return self.ledger.seqPages(s.seq) catch |err| return mapLedgerErr(err);
    }

    pub fn ssmStateHandle(self: *const SlotPool, handle: Handle) Error!u64 {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        return self.ledger.seqRecurrentHandle(s.seq) catch |err| return mapLedgerErr(err);
    }

    pub fn ssmHandleAt(self: *const SlotPool, handle: Handle, token_pos: u32) Error!u64 {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        return self.ledger.seqRecurrentHandleAt(s.seq, token_pos) catch |err| return mapLedgerErr(err);
    }

    pub fn slotInfo(self: *const SlotPool, handle: Handle) Error!SlotInfo {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        const klen = self.ledger.seqLen(s.seq) catch |err| return mapLedgerErr(err);
        const pages = self.ledger.seqPages(s.seq) catch |err| return mapLedgerErr(err);
        const ssm_h = self.ledger.seqRecurrentHandle(s.seq) catch |err| return mapLedgerErr(err);
        return .{
            .slot_handle = s.handle,
            .request_id = s.request_id,
            .ssm_state_handle = ssm_h,
            .prompt_len = s.prompt_len,
            .prefilled_tokens = s.prefilled_tokens,
            .generated_tokens = s.generated_tokens,
            .max_new_tokens = s.max_new_tokens,
            .kv_len = klen,
            .kv_page_count = @intCast(pages.len),
            .phase = @intFromEnum(s.phase),
            .priority = s.priority,
        };
    }

    pub fn pageRefCount(self: *const SlotPool, page_id: u32) u32 {
        return self.ledger.pageRefs(page_id) catch 0;
    }

    pub fn radixPageRefCount(self: *const SlotPool, page_id: u32) u32 {
        return self.ledger.pageRadixRefs(page_id) catch 0;
    }

    pub fn freePageCount(self: *const SlotPool) u32 {
        return self.ledger.stats().free_pages;
    }

    pub fn usedPageCount(self: *const SlotPool) u32 {
        return self.cfg.total_pages -| self.freePageCount();
    }

    pub fn pagesForTokens(self: *const SlotPool, num_tokens: u32) u32 {
        if (num_tokens == 0) return 0;
        return std.math.divCeil(u32, num_tokens, self.cfg.page_size) catch unreachable;
    }

    // ── O(1) Dense Slot Compaction Helpers ───────────────────────────────────

    fn addToActive(self: *SlotPool, s: *Slot, handle: Handle) void {
        const pos: u16 = @intCast(self.active_count);
        self.active_slots[pos] = handle;
        s.active_pos = pos;
        self.active_count += 1;
    }

    fn removeFromActive(self: *SlotPool, s: *Slot) void {
        const pos = s.active_pos;
        if (pos == INVALID_POS) return;
        self.active_count -= 1;
        const last_pos: u16 = @intCast(self.active_count);
        if (pos != last_pos) {
            const moved_handle = self.active_slots[last_pos];
            self.active_slots[pos] = moved_handle;
            self.slots.resolve(moved_handle).?.active_pos = pos;
        }
        s.active_pos = INVALID_POS;
    }

    fn addToPhaseList(list: []Handle, count: *usize, s: *Slot, handle: Handle) void {
        const pos: u16 = @intCast(count.*);
        list[pos] = handle;
        s.phase_pos = pos;
        count.* += 1;
    }

    fn removeFromPhaseList(self: *SlotPool, list: []Handle, count: *usize, s: *Slot) void {
        const pos = s.phase_pos;
        if (pos == INVALID_POS) return;
        count.* -= 1;
        const last_pos: u16 = @intCast(count.*);
        if (pos != last_pos) {
            const moved_handle = list[last_pos];
            list[pos] = moved_handle;
            self.slots.resolve(moved_handle).?.phase_pos = pos;
        }
        s.phase_pos = INVALID_POS;
    }

    fn appendCommittedToOwnedLedger(self: *SlotPool, seq: SeqHandle, tokens: []const i32) Error!void {
        std.debug.assert(self.allow_host_commit);
        if (tokens.len == 0) return;
        const tok = self.ledger.bind(
            DEFAULT_HOST_QUEUE_ID,
            &.{.{
                .seq = seq,
                .append = @intCast(tokens.len),
                .tokens = tokens,
            }},
            .{},
        ) catch |err| return mapLedgerErr(err);
        self.ledger.complete(tok, .ok) catch |err| return mapLedgerErr(err);
    }

    /// Everything that can refuse `state_handle`, before the tokens up to `token_pos` are counted. So a commit takes
    /// the tokens and the handle, or nothing.
    fn prepareStateHandle(self: *SlotPool, seq: SeqHandle, token_pos: u32, state_handle: u64) Error!void {
        if (state_handle == 0) return;
        if (!self.cfg.state_kinds.hasRecurrent()) return Error.InvalidConfig;
        if (self.owns_ledger) return Error.StateHandleUnsupported;
        self.ledger.prepareRecurrentCheckpoint(seq, token_pos, state_handle) catch |err| return mapLedgerErr(err);
    }

    fn recordStateHandle(self: *SlotPool, seq: SeqHandle, token_pos: u32, state_handle: u64) void {
        if (state_handle == 0) return;
        self.ledger.recordRecurrentCheckpoint(seq, token_pos, state_handle) catch unreachable; // `prepareStateHandle`
    }

    // ── Slot Lifecycle (`free -> prefilling -> decoding -> finishing -> free`) ─

    pub fn acquire(
        self: *SlotPool,
        request_id: u64,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        priority: u8,
        flags: u8,
    ) Error!Handle {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        if (prompt_tokens.len == 0) return Error.InvalidConfig;
        if (self.active_count >= self.cfg.max_slots) return Error.PoolExhausted;

        var tokens_copy: std.ArrayListUnmanaged(i32) = .empty;
        errdefer tokens_copy.deinit(self.allocator);
        tokens_copy.appendSlice(self.allocator, prompt_tokens) catch return Error.OutOfMemory;

        const seq = self.ledger.open() catch |err| return mapLedgerErr(err);
        errdefer _ = self.ledger.end(seq, 0, null) catch {};

        const handle = self.slots.acquire(self.allocator, .{
            .seq = seq,
            .request_id = request_id,
            .phase = .prefilling,
            .priority = priority,
            .flags = flags,
            .prompt_len = @intCast(prompt_tokens.len),
            .max_new_tokens = max_new_tokens,
            .tokens = tokens_copy,
        }) catch return Error.OutOfMemory;

        const s = self.slots.resolve(handle).?;
        s.handle = handle;
        self.addToActive(s, handle);
        addToPhaseList(self.prefilling_slots, &self.prefilling_count, s, handle);
        return handle;
    }

    pub fn get(self: *SlotPool, handle: Handle) Error!*Slot {
        return self.slots.resolve(handle) orelse return Error.StaleHandle;
    }

    pub fn getConst(self: *const SlotPool, handle: Handle) Error!*const Slot {
        return self.slots.resolve(handle) orelse return Error.StaleHandle;
    }

    /// Strict slot lifecycle state transition:
    /// - `prefilling -> decoding`
    /// - `prefilling -> finishing`
    /// - `decoding   -> finishing`
    /// (`free -> prefilling` happens only via `acquire`; `finishing -> free` only via `release`.)
    pub fn transition(self: *SlotPool, handle: Handle, new_phase: SlotPhase) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase == new_phase) return;

        switch (s.phase) {
            .prefilling => switch (new_phase) {
                .decoding => {
                    self.removeFromPhaseList(self.prefilling_slots, &self.prefilling_count, s);
                    addToPhaseList(self.decoding_slots, &self.decoding_count, s, handle);
                    s.phase = .decoding;
                },
                .finishing => {
                    self.removeFromPhaseList(self.prefilling_slots, &self.prefilling_count, s);
                    s.phase = .finishing;
                },
                else => return Error.InvalidTransition,
            },
            .decoding => switch (new_phase) {
                .finishing => {
                    self.removeFromPhaseList(self.decoding_slots, &self.decoding_count, s);
                    s.phase = .finishing;
                },
                else => return Error.InvalidTransition,
            },
            .free, .finishing => return Error.InvalidTransition,
        }
    }

    /// Release a `.finishing` slot. Ends the authoritative sequence in `self.ledger` FIRST and
    /// propagates any ledger error before modifying or retiring slot state (`#409` B08).
    /// Failing closed intentionally keeps the slot intact if an external caller broke ownership
    /// (e.g. double-ended `s.seq`); `deinit` reclaims remaining slot buffers on teardown.
    pub fn release(self: *SlotPool, handle: Handle) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .finishing) return Error.InvalidTransition;

        _ = self.ledger.end(s.seq, 0, null) catch |err| return mapLedgerErr(err);

        self.removeFromActive(s);
        s.deinitBuffers(self.allocator);
        s.* = .{};

        std.debug.assert(self.slots.retire(handle));
    }

    /// Transition an active slot to `.finishing` (if not already) and release it cleanly.
    /// Ends the sequence in `self.ledger` BEFORE transitioning/retiring slot state so a failing
    /// `ledger.end` leaves the slot untouched (`#409` B08).
    pub fn releaseImmediate(self: *SlotPool, handle: Handle) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        const phase = s.phase;
        if (phase == .free) return Error.InvalidTransition;

        _ = self.ledger.end(s.seq, 0, null) catch |err| return mapLedgerErr(err);

        switch (phase) {
            .prefilling => self.removeFromPhaseList(self.prefilling_slots, &self.prefilling_count, s),
            .decoding => self.removeFromPhaseList(self.decoding_slots, &self.decoding_count, s),
            .finishing => {},
            .free => unreachable,
        }
        self.removeFromActive(s);
        s.deinitBuffers(self.allocator);
        s.* = .{};

        std.debug.assert(self.slots.retire(handle));
    }

    // ── Prefix Attach, Prefill, Decode & Unified Rollback (Ledger-Backed) ────

    /// Attach restored prefix KV pages from `RadixPrefixCache` to a freshly-acquired `.prefilling`
    /// slot via `Ledger.attachWholePrefix`: all `cached_tokens` or, with an error, no change.
    pub fn attachPrefixPages(
        self: *SlotPool,
        handle: Handle,
        cached_pages: []const u32,
        cached_tokens: u32,
        prefix_pin: Handle,
        ssm_checkpoint_handle: u64,
    ) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .prefilling) return Error.InvalidTransition;
        const cur_pages = self.ledger.seqPages(s.seq) catch |err| return mapLedgerErr(err);
        if (cur_pages.len > 0 or cached_tokens > s.prompt_len) return Error.InvalidConfig;
        if (!self.cfg.state_kinds.hasRecurrent() and ssm_checkpoint_handle != 0) {
            return Error.InvalidConfig;
        }
        if (self.cfg.state_kinds.hasRecurrent() and cached_tokens > 0 and ssm_checkpoint_handle == 0) {
            return Error.InvalidConfig;
        }

        if (self.owns_ledger and ssm_checkpoint_handle != 0) return Error.StateHandleUnsupported;

        const cp: ?SsmCheckpoint = if (ssm_checkpoint_handle != 0)
            .{ .token_pos = cached_tokens, .state_handle = ssm_checkpoint_handle }
        else
            null;

        const rp = self.ledger.attachWholePrefix(
            s.seq,
            cached_pages,
            s.tokens.items[0..cached_tokens],
            cp,
        ) catch |err| return mapLedgerErr(err);

        s.shared_prefix_pages = rp.token_pos / self.cfg.page_size;
        s.prefix_pin = prefix_pin;
        s.cached_prefix_tokens = rp.token_pos;
        s.prefilled_tokens = rp.token_pos;
    }

    /// Advance prefill progress by `tokens_processed`, committing newly prefilled tokens into the
    /// shared `*quickcache.Ledger` (or accepting an already-committed shared-ledger lease) and
    /// recording any SSM checkpoint handle.
    pub fn advancePrefill(self: *SlotPool, handle: Handle, tokens_processed: u32, ssm_handle: u64) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .prefilling) return Error.InvalidTransition;

        const cur_len = self.ledger.seqLen(s.seq) catch |err| return mapLedgerErr(err);
        const new_pre = @min(s.prompt_len, s.prefilled_tokens +| tokens_processed);
        try self.prepareStateHandle(s.seq, new_pre, ssm_handle);

        if (cur_len < new_pre) {
            // Borrowed shared ledger: only the GPU executor may bind/commit KV writes; host
            // callers must never fabricate a queue id or advance `len` past GPU-written KV.
            if (!self.allow_host_commit) return Error.InvalidTransition;
            try self.appendCommittedToOwnedLedger(s.seq, s.tokens.items[cur_len..new_pre]);
        } else if (cur_len == new_pre) {
            // Shared-ledger path: external executor already bound + completed this chunk.
            const ledger_toks = self.ledger.seqTokens(s.seq) catch |err| return mapLedgerErr(err);
            if (!std.mem.eql(i32, ledger_toks[0..new_pre], s.tokens.items[0..new_pre])) {
                return Error.InvalidConfig;
            }
        } else {
            return Error.InvalidTransition;
        }

        self.recordStateHandle(s.seq, new_pre, ssm_handle);
        s.prefilled_tokens = new_pre;
    }

    /// Append decoded tokens to a `.decoding` slot, committing them into the shared
    /// `*quickcache.Ledger` (or accepting an already-committed shared-ledger lease) and recording
    /// any SSM checkpoint handle.
    pub fn appendDecodedTokens(
        self: *SlotPool,
        handle: Handle,
        new_tokens: []const i32,
        ssm_handle: u64,
    ) Error!void {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .decoding) return Error.InvalidTransition;

        const expected_prev = s.prompt_len +| s.generated_tokens;
        const expected_new = expected_prev +| @as(u32, @intCast(new_tokens.len));
        const cur_len = self.ledger.seqLen(s.seq) catch |err| return mapLedgerErr(err);
        try self.prepareStateHandle(s.seq, expected_new, ssm_handle);

        // Reserve CPU token buffer before mutating the ledger so OOM is atomic.
        s.tokens.ensureUnusedCapacity(self.allocator, new_tokens.len) catch return Error.OutOfMemory;

        if (cur_len == expected_prev) {
            // Borrowed shared ledger: only the GPU executor may bind/commit KV writes.
            if (!self.allow_host_commit) {
                if (new_tokens.len > 0) return Error.InvalidTransition;
            } else {
                try self.appendCommittedToOwnedLedger(s.seq, new_tokens);
            }
        } else if (cur_len == expected_new) {
            // Shared-ledger path: external executor already bound + completed these tokens.
            const ledger_toks = self.ledger.seqTokens(s.seq) catch |err| return mapLedgerErr(err);
            if (!std.mem.eql(i32, ledger_toks[expected_prev..expected_new], new_tokens)) {
                return Error.InvalidConfig;
            }
        } else {
            return Error.InvalidTransition;
        }

        self.recordStateHandle(s.seq, expected_new, ssm_handle);
        s.tokens.appendSliceAssumeCapacity(new_tokens);
        s.generated_tokens +|= @intCast(new_tokens.len);
    }

    /// Roll back / truncate a slot's KV length, page table, token history, and SSM checkpoints
    /// via `Ledger.rewind` (which delegates to `restore_point.restorePoint` so KV and recurrent
    /// state always land at the exact same position). Below `Slot.rollback_floor` it changes nothing and
    /// returns `Error.InvalidRollback`.
    pub fn rollbackTo(self: *SlotPool, handle: Handle, target_kv_len: u32) Error!RollbackResult {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .prefilling and s.phase != .decoding) return Error.InvalidTransition;

        const checkpoints = self.ledger.seqRecurrentCheckpoints(s.seq) catch |err| return mapLedgerErr(err);
        if (restore_point.restorePoint(self.cfg.state_kinds, target_kv_len, checkpoints).token_pos < s.rollback_floor) {
            return Error.InvalidRollback;
        }
        const rw = self.ledger.rewind(s.seq, target_kv_len) catch |err| return mapLedgerErr(err);
        const restored_pos = rw.new_len;

        if (restored_pos >= s.prompt_len) {
            s.generated_tokens = restored_pos - s.prompt_len;
            if (s.tokens.items.len > restored_pos) {
                s.tokens.shrinkRetainingCapacity(restored_pos);
            }
        } else {
            // Rewound into prompt region (e.g., partial prefill rollback or hybrid checkpoint
            // clamp before `prompt_len`): return a decoding slot to `.prefilling` so remaining
            // prompt tokens `[restored_pos..prompt_len)` are re-prefilled into both KV and SSM.
            if (s.phase == .decoding) {
                self.removeFromPhaseList(self.decoding_slots, &self.decoding_count, s);
                addToPhaseList(self.prefilling_slots, &self.prefilling_count, s, handle);
                s.phase = .prefilling;
            }
            s.generated_tokens = 0;
            s.prefilled_tokens = restored_pos;
            if (s.tokens.items.len > s.prompt_len) {
                s.tokens.shrinkRetainingCapacity(s.prompt_len);
            }
        }

        const keep_pages = self.pagesForTokens(restored_pos);
        if (s.shared_prefix_pages > keep_pages) {
            s.shared_prefix_pages = keep_pages;
        }
        if (s.cached_prefix_tokens > restored_pos) {
            s.cached_prefix_tokens = restored_pos;
        }

        return .{
            .new_kv_len = restored_pos,
            .rewound_tokens = rw.rewound_tokens,
            .freed_pages = rw.freed_pages,
            .checkpoint_pos = if (rw.recurrent_handle != 0) restored_pos else 0,
            .restored_ssm_handle = rw.recurrent_handle,
        };
    }

    /// Convenience speculative-decode rejection rewind: drops `rejected_tokens` from the end
    /// of a `.decoding` slot (clamped at `prompt_len` so prompt KV is never corrupted).
    pub fn rewindSpeculative(self: *SlotPool, handle: Handle, rejected_tokens: u32) Error!RollbackResult {
        self.ledger.checkOwnerThread() catch return Error.WrongThread;
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .decoding) return Error.InvalidTransition;
        const cur_len = self.ledger.seqLen(s.seq) catch |err| return mapLedgerErr(err);
        const target = @max(s.prompt_len, cur_len -| rejected_tokens);
        return self.rollbackTo(handle, target);
    }

    // ── O(1) Compacted Active / Phase Slices ─────────────────────────────────

    pub fn activeSlots(self: *const SlotPool) []const Handle {
        return self.active_slots[0..self.active_count];
    }

    pub fn prefillingSlots(self: *const SlotPool) []const Handle {
        return self.prefilling_slots[0..self.prefilling_count];
    }

    pub fn decodingSlots(self: *const SlotPool) []const Handle {
        return self.decoding_slots[0..self.decoding_count];
    }

    /// How many requests `acquire` can take now. A shared ledger can have fewer free sequences than this pool has slots:
    /// others use it, and a cancelled request keeps its sequence until its step is done.
    pub fn freeSlotCount(self: *const SlotPool) u16 {
        return @intCast(@min(self.cfg.max_slots - self.active_count, self.ledger.free_slot_top));
    }

    pub fn stats(self: *const SlotPool) SlotPoolStats {
        return .{
            .max_slots = self.cfg.max_slots,
            .active_slots = @intCast(self.active_count),
            .prefilling_slots = @intCast(self.prefilling_count),
            .decoding_slots = @intCast(self.decoding_count),
            .total_pages = self.cfg.total_pages,
            .free_pages = self.freePageCount(),
            .page_size = self.cfg.page_size,
        };
    }
};
