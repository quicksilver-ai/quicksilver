// SPDX-License-Identifier: Apache-2.0

//! `SlotPool` — Continuous Batching Slot Pool, KV Page Allocator & SSM Checkpoint Manager.
//!
//! Manages request slots for `B=1..64` (or configurable) continuous batching with:
//! - Generation-tagged `qslifecycle.Handle`s backed by a growable `SlotTable(Slot)`: releasing a
//!   slot ends its generation, so a stale handle is always refused with `Error.StaleHandle` even
//!   after the underlying slot index is reused (#406). Retiring a slot at `maxInt(u32)` permanently
//!   retires that table index and grows the table without reducing `max_slots` live capacity.
//! - Strict slot lifecycle state machine: `free -> prefilling -> decoding -> finishing -> free`
//!   (plus `prefilling -> finishing` on cancellation or 0-token completion).
//! - Per-slot token history, KV sequence length, physical KV page table, and SSM/GDN checkpoint
//!   handles for hybrid attention + linear-attention / state-space architectures.
//! - Ref-counted physical KV page pool (`allocPage` / `retainPage` / `releasePage`) so prefix
//!   pages shared between `RadixPrefixCache` and multiple active slots never double-free or leak.
//! - Speculative decode rejection rollback (`rollbackTo` / `rewindSpeculative`) that truncates
//!   token history, releases excess KV pages, and restores the latest valid SSM/GDN checkpoint.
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

pub const INVALID_POS: u16 = std.math.maxInt(u16);

pub const Error = error{
    InvalidConfig,
    StaleHandle,
    InvalidPage,
    InvalidTransition,
    PoolExhausted,
    OutOfKvPages,
    InvalidRollback,
    DoubleFree,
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
    request_id: u64 = 0,
    phase: SlotPhase = .free,
    priority: u8 = 1,
    flags: u8 = 0,
    prompt_len: u32 = 0,
    prefilled_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    max_new_tokens: u32 = 0,
    kv_len: u32 = 0,
    cached_prefix_tokens: u32 = 0,
    shared_prefix_pages: u32 = 0,
    /// Per-holder radix pin handle owned by this slot (`Handle.invalid` when unpinned).
    prefix_pin: Handle = Handle.invalid,
    ssm_state_handle: u64 = 0,
    reserved_bytes: u64 = 0,
    enqueued_step: u64 = 0,
    /// Dense indices into `SlotPool`'s O(1) compacted arrays.
    active_pos: u16 = INVALID_POS,
    phase_pos: u16 = INVALID_POS,

    /// Per-slot token history (prompt tokens followed by accepted generated tokens).
    tokens: std.ArrayListUnmanaged(i32) = .empty,
    /// Physical KV page IDs held by this slot (each page holds a refcount in `SlotPool`).
    kv_pages: std.ArrayListUnmanaged(u32) = .empty,
    /// Ordered SSM/GDN state checkpoints recorded along the sequence for fast rollback.
    ssm_checkpoints: std.ArrayListUnmanaged(SsmCheckpoint) = .empty,

    pub fn remainingPrefill(self: *const Slot) u32 {
        return self.prompt_len -| self.prefilled_tokens;
    }

    pub fn remainingDecode(self: *const Slot) u32 {
        return self.max_new_tokens -| self.generated_tokens;
    }

    pub fn tokenHistory(self: *const Slot) []const i32 {
        return self.tokens.items;
    }

    pub fn pageTable(self: *const Slot) []const u32 {
        return self.kv_pages.items;
    }

    /// Return the SSM/GDN checkpoint handle recorded at exact `token_pos`, or 0 if none exists.
    pub fn ssmHandleAt(self: *const Slot, token_pos: u32) u64 {
        for (self.ssm_checkpoints.items) |cp| {
            if (cp.token_pos == token_pos) return cp.state_handle;
        }
        return 0;
    }

    pub fn info(self: *const Slot) SlotInfo {
        return .{
            .slot_handle = self.handle,
            .request_id = self.request_id,
            .ssm_state_handle = self.ssm_state_handle,
            .prompt_len = self.prompt_len,
            .prefilled_tokens = self.prefilled_tokens,
            .generated_tokens = self.generated_tokens,
            .max_new_tokens = self.max_new_tokens,
            .kv_len = self.kv_len,
            .kv_page_count = @intCast(self.kv_pages.items.len),
            .phase = @intFromEnum(self.phase),
            .priority = self.priority,
        };
    }

    fn deinitBuffers(self: *Slot, allocator: Allocator) void {
        self.tokens.deinit(allocator);
        self.kv_pages.deinit(allocator);
        self.ssm_checkpoints.deinit(allocator);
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

pub const SlotPool = struct {
    allocator: Allocator,
    cfg: SlotPoolConfig,
    slots: SlotTable(Slot) = .{},

    // O(1) dense compacted active/phase slot handle arrays (bounded by `cfg.max_slots`).
    active_slots: []Handle,
    active_count: usize = 0,
    prefilling_slots: []Handle,
    prefilling_count: usize = 0,
    decoding_slots: []Handle,
    decoding_count: usize = 0,

    // Ref-counted physical KV page pool.
    free_page_stack: []u32,
    free_page_top: usize,
    page_refcounts: []u32,

    pub fn init(allocator: Allocator, cfg: SlotPoolConfig) Error!SlotPool {
        if (cfg.max_slots == 0 or cfg.max_slots >= INVALID_POS or
            cfg.total_pages == 0 or cfg.page_size == 0 or cfg.bytes_per_page == 0 or
            !cfg.state_kinds.isValid())
        {
            return Error.InvalidConfig;
        }

        const n_slots: usize = cfg.max_slots;
        const n_pages: usize = cfg.total_pages;

        const active_slots = allocator.alloc(Handle, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(active_slots);
        const prefilling_slots = allocator.alloc(Handle, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(prefilling_slots);
        const decoding_slots = allocator.alloc(Handle, n_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(decoding_slots);

        const free_page_stack = allocator.alloc(u32, n_pages) catch return Error.OutOfMemory;
        errdefer allocator.free(free_page_stack);
        for (0..n_pages) |i| {
            free_page_stack[i] = @intCast(n_pages - 1 - i);
        }

        const page_refcounts = allocator.alloc(u32, n_pages) catch return Error.OutOfMemory;
        @memset(page_refcounts, 0);

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .active_slots = active_slots,
            .prefilling_slots = prefilling_slots,
            .decoding_slots = decoding_slots,
            .free_page_stack = free_page_stack,
            .free_page_top = n_pages,
            .page_refcounts = page_refcounts,
        };
    }

    pub fn deinit(self: *SlotPool) void {
        var it = self.slots.liveIterator();
        while (it.next()) |entry| {
            entry.value.deinitBuffers(self.allocator);
        }
        self.slots.deinit(self.allocator);
        self.allocator.free(self.active_slots);
        self.allocator.free(self.prefilling_slots);
        self.allocator.free(self.decoding_slots);
        self.allocator.free(self.free_page_stack);
        self.allocator.free(self.page_refcounts);
    }

    // ── Physical KV Page Management (Ref-Counted, O(1)) ──────────────────────

    pub fn allocPage(self: *SlotPool) Error!u32 {
        if (self.free_page_top == 0) return Error.OutOfKvPages;
        self.free_page_top -= 1;
        const pid = self.free_page_stack[self.free_page_top];
        self.page_refcounts[pid] = 1;
        return pid;
    }

    pub fn retainPage(self: *SlotPool, page_id: u32) Error!void {
        if (page_id >= self.cfg.total_pages) return Error.InvalidPage;
        if (self.page_refcounts[page_id] == 0) return Error.InvalidPage;
        self.page_refcounts[page_id] += 1;
    }

    pub fn releasePage(self: *SlotPool, page_id: u32) Error!void {
        if (page_id >= self.cfg.total_pages) return Error.InvalidPage;
        if (self.page_refcounts[page_id] == 0) return Error.DoubleFree;
        self.page_refcounts[page_id] -= 1;
        if (self.page_refcounts[page_id] == 0) {
            self.free_page_stack[self.free_page_top] = page_id;
            self.free_page_top += 1;
        }
    }

    pub fn pageRefCount(self: *const SlotPool, page_id: u32) u32 {
        if (page_id >= self.cfg.total_pages) return 0;
        return self.page_refcounts[page_id];
    }

    pub fn freePageCount(self: *const SlotPool) u32 {
        return @intCast(self.free_page_top);
    }

    pub fn usedPageCount(self: *const SlotPool) u32 {
        return self.cfg.total_pages - @as(u32, @intCast(self.free_page_top));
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

    // ── Slot Lifecycle (`free -> prefilling -> decoding -> finishing -> free`) ─

    pub fn acquire(
        self: *SlotPool,
        request_id: u64,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        priority: u8,
        flags: u8,
    ) Error!Handle {
        if (prompt_tokens.len == 0) return Error.InvalidConfig;
        if (self.active_count >= self.cfg.max_slots) return Error.PoolExhausted;

        var tokens_copy: std.ArrayListUnmanaged(i32) = .empty;
        errdefer tokens_copy.deinit(self.allocator);
        tokens_copy.appendSlice(self.allocator, prompt_tokens) catch return Error.OutOfMemory;

        const handle = self.slots.acquire(self.allocator, .{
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

    /// Release a `.finishing` slot, releasing all held physical KV page refs and retiring its handle.
    pub fn release(self: *SlotPool, handle: Handle) Error!void {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .finishing) return Error.InvalidTransition;

        for (s.kv_pages.items) |pid| {
            self.releasePage(pid) catch {};
        }
        self.removeFromActive(s);
        s.deinitBuffers(self.allocator);
        s.* = .{};

        std.debug.assert(self.slots.retire(handle));
    }

    /// Transition an active slot to `.finishing` (if not already) and immediately release it.
    pub fn releaseImmediate(self: *SlotPool, handle: Handle) Error!void {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        const phase = s.phase;
        if (phase == .free) return Error.InvalidTransition;
        if (phase != .finishing) {
            try self.transition(handle, .finishing);
        }
        try self.release(handle);
    }

    // ── Prefix Attach, Page Growth, Token History & SSM Checkpoints ──────────

    /// Attach restored prefix KV pages from `RadixPrefixCache` to a freshly-acquired `.prefilling` slot.
    /// Increments refcounts on every attached page in `SlotPool` atomically.
    pub fn attachPrefixPages(
        self: *SlotPool,
        handle: Handle,
        cached_pages: []const u32,
        cached_tokens: u32,
        prefix_pin: Handle,
        ssm_checkpoint_handle: u64,
    ) Error!void {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .prefilling) return Error.InvalidTransition;
        if (s.kv_pages.items.len > 0 or cached_tokens > s.prompt_len) return Error.InvalidConfig;
        if (!self.cfg.state_kinds.hasRecurrent() and ssm_checkpoint_handle != 0) {
            return Error.InvalidConfig;
        }
        if (self.cfg.state_kinds.hasRecurrent() and cached_tokens > 0 and ssm_checkpoint_handle == 0) {
            return Error.InvalidConfig;
        }

        s.kv_pages.ensureUnusedCapacity(self.allocator, cached_pages.len) catch return Error.OutOfMemory;
        if (ssm_checkpoint_handle != 0) {
            s.ssm_checkpoints.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
        }
        var retained: usize = 0;
        errdefer for (0..retained) |i| {
            self.releasePage(cached_pages[i]) catch {};
        };
        for (cached_pages) |pid| {
            try self.retainPage(pid);
            retained += 1;
        }
        s.kv_pages.appendSliceAssumeCapacity(cached_pages);
        s.shared_prefix_pages = @intCast(cached_pages.len);
        s.prefix_pin = prefix_pin;
        s.cached_prefix_tokens = cached_tokens;
        s.prefilled_tokens = cached_tokens;
        s.kv_len = cached_tokens;

        if (ssm_checkpoint_handle != 0) {
            s.ssm_state_handle = ssm_checkpoint_handle;
            self.recordSsmCheckpoint(handle, cached_tokens, ssm_checkpoint_handle) catch unreachable;
        }
    }

    /// Ensure the slot owns enough physical KV pages to hold `target_kv_len` tokens.
    /// Atomic on `OutOfKvPages` or `OutOfMemory`.
    pub fn ensurePagesForLen(self: *SlotPool, handle: Handle, target_kv_len: u32) Error!u32 {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase == .free) return Error.InvalidTransition;

        const need_pages = self.pagesForTokens(target_kv_len);
        const cur_pages: u32 = @intCast(s.kv_pages.items.len);
        if (need_pages <= cur_pages) return 0;

        const delta = need_pages - cur_pages;
        if (self.free_page_top < delta) return Error.OutOfKvPages;

        s.kv_pages.ensureUnusedCapacity(self.allocator, delta) catch return Error.OutOfMemory;
        var added: u32 = 0;
        errdefer for (0..added) |_| {
            const popped = s.kv_pages.pop().?;
            self.releasePage(popped) catch {};
        };
        while (added < delta) : (added += 1) {
            const pid = try self.allocPage();
            s.kv_pages.appendAssumeCapacity(pid);
        }
        return delta;
    }

    /// Record (or update) an SSM/GDN checkpoint handle at `token_pos`.
    pub fn recordSsmCheckpoint(self: *SlotPool, handle: Handle, token_pos: u32, state_handle: u64) Error!void {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase == .free) return Error.InvalidTransition;
        if (!self.cfg.state_kinds.hasRecurrent() and state_handle != 0) return Error.InvalidConfig;

        s.ssm_state_handle = state_handle;
        if (state_handle == 0) return;

        // Replace existing checkpoint at same position, or append in monotonic `token_pos` order.
        var i: usize = s.ssm_checkpoints.items.len;
        while (i > 0) {
            i -= 1;
            if (s.ssm_checkpoints.items[i].token_pos == token_pos) {
                s.ssm_checkpoints.items[i].state_handle = state_handle;
                return;
            }
            if (s.ssm_checkpoints.items[i].token_pos < token_pos) {
                s.ssm_checkpoints.insert(self.allocator, i + 1, .{
                    .token_pos = token_pos,
                    .state_handle = state_handle,
                }) catch return Error.OutOfMemory;
                return;
            }
        }
        s.ssm_checkpoints.insert(self.allocator, 0, .{
            .token_pos = token_pos,
            .state_handle = state_handle,
        }) catch return Error.OutOfMemory;
    }

    /// Advance prefill progress by `tokens_processed`, allocating KV pages as needed.
    pub fn advancePrefill(self: *SlotPool, handle: Handle, tokens_processed: u32, ssm_handle: u64) Error!void {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .prefilling) return Error.InvalidTransition;
        if (!self.cfg.state_kinds.hasRecurrent() and ssm_handle != 0) return Error.InvalidConfig;

        const new_pre = @min(s.prompt_len, s.prefilled_tokens +| tokens_processed);
        _ = try self.ensurePagesForLen(handle, new_pre);
        s.prefilled_tokens = new_pre;
        s.kv_len = new_pre;
        if (ssm_handle != 0) {
            try self.recordSsmCheckpoint(handle, new_pre, ssm_handle);
        }
    }

    /// Append decoded tokens to a `.decoding` slot, growing its KV page table and recording any SSM handle.
    pub fn appendDecodedTokens(
        self: *SlotPool,
        handle: Handle,
        new_tokens: []const i32,
        ssm_handle: u64,
    ) Error!void {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .decoding) return Error.InvalidTransition;
        if (!self.cfg.state_kinds.hasRecurrent() and ssm_handle != 0) return Error.InvalidConfig;

        const target_kv_len = s.kv_len +| @as(u32, @intCast(new_tokens.len));
        // Reserve CPU buffers before allocating physical KV pages so OOM is atomic.
        s.tokens.ensureUnusedCapacity(self.allocator, new_tokens.len) catch return Error.OutOfMemory;
        if (ssm_handle != 0) {
            s.ssm_checkpoints.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
        }
        _ = try self.ensurePagesForLen(handle, target_kv_len);
        s.tokens.appendSliceAssumeCapacity(new_tokens);
        s.kv_len = target_kv_len;
        s.generated_tokens +|= @intCast(new_tokens.len);
        if (ssm_handle != 0) {
            self.recordSsmCheckpoint(handle, target_kv_len, ssm_handle) catch unreachable;
        }
    }

    /// Roll back / truncate a slot's KV length, token history, page table, and SSM checkpoints
    /// via `restore_point.restorePoint` so KV and recurrent state always land at the same position
    /// (used on speculative decode rejection or partial prefill rewind).
    pub fn rollbackTo(self: *SlotPool, handle: Handle, target_kv_len: u32) Error!RollbackResult {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .prefilling and s.phase != .decoding) return Error.InvalidTransition;
        if (target_kv_len > s.kv_len) return Error.InvalidRollback;

        const rp = restore_point.restorePoint(
            self.cfg.state_kinds,
            target_kv_len,
            s.ssm_checkpoints.items,
        );
        const restored_pos = rp.token_pos;

        const rewound = s.kv_len - restored_pos;
        s.kv_len = restored_pos;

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

        // Release excess trailing physical KV pages.
        const keep_pages = self.pagesForTokens(restored_pos);
        var freed_pages: u32 = 0;
        while (s.kv_pages.items.len > keep_pages) {
            const pid = s.kv_pages.pop().?;
            self.releasePage(pid) catch {};
            freed_pages += 1;
        }
        if (s.shared_prefix_pages > keep_pages) {
            s.shared_prefix_pages = keep_pages;
        }
        if (s.cached_prefix_tokens > restored_pos) {
            s.cached_prefix_tokens = restored_pos;
        }

        // Truncate SSM checkpoints past `restored_pos` and install the unified handle.
        while (s.ssm_checkpoints.items.len > 0 and
            s.ssm_checkpoints.items[s.ssm_checkpoints.items.len - 1].token_pos > restored_pos)
        {
            _ = s.ssm_checkpoints.pop();
        }
        s.ssm_state_handle = rp.recurrent_handle;

        return .{
            .new_kv_len = restored_pos,
            .rewound_tokens = rewound,
            .freed_pages = freed_pages,
            .checkpoint_pos = if (rp.recurrent_handle != 0) restored_pos else 0,
            .restored_ssm_handle = rp.recurrent_handle,
        };
    }

    /// Convenience speculative-decode rejection rewind: drops `rejected_tokens` from the end
    /// of a `.decoding` slot (clamped at `prompt_len` so prompt KV is never corrupted).
    pub fn rewindSpeculative(self: *SlotPool, handle: Handle, rejected_tokens: u32) Error!RollbackResult {
        const s = self.slots.resolve(handle) orelse return Error.StaleHandle;
        if (s.phase != .decoding) return Error.InvalidTransition;
        const target = @max(s.prompt_len, s.kv_len -| rejected_tokens);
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

    pub fn freeSlotCount(self: *const SlotPool) u16 {
        return @intCast(self.cfg.max_slots - self.active_count);
    }

    pub fn stats(self: *const SlotPool) SlotPoolStats {
        return .{
            .max_slots = self.cfg.max_slots,
            .active_slots = @intCast(self.active_count),
            .prefilling_slots = @intCast(self.prefilling_count),
            .decoding_slots = @intCast(self.decoding_count),
            .total_pages = self.cfg.total_pages,
            .free_pages = @intCast(self.free_page_top),
            .page_size = self.cfg.page_size,
        };
    }
};
