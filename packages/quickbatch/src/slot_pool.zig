//! `SlotPool` — Continuous Batching Slot Lifecycle & SSM Checkpoint Manager backed by `quicksilver.kv.Ledger`.
//!
//! Manages request scheduling metadata for `B=1..64` (or configurable) continuous batching on top
//! of a single shared `*kv.Ledger` (`B10`):
//! - Strict slot lifecycle state machine: `free -> prefilling -> decoding -> finishing -> free`
//!   (plus `prefilling -> finishing` on cancellation or 0-token completion).
//! - Single slot & page owner (`B07`, `B08`, `B10`): delegates `open`, `attachPrefix`, `rewind`,
//!   and `end` directly to `*kv.Ledger`. Holds NO second page allocator, NO `Slot.kv_pages`, and
//!   NO independent `Slot.kv_len` fact. All APIs identify slots by 64-bit `kv.SeqHandle`
//!   (`slot: u32`, `generation: u32`, permanently retired at `maxInt(u32)`).
//! - Mid-step cancellation (`B07`): `release` calls `ledger.end(handle, 0, null)` so slots with
//!   open leases remain `.ending` (and their pages `.draining`) in the ledger until completion,
//!   and cannot be re-issued prematurely.
//! - Speculative decode rejection & rollback (`B05`, `B06`): delegates to `ledger.rewind`,
//!   keeping shared prefix pages read-only so subsequent appends trigger ledger COW.
//! - O(1) dense active-slot compaction (`activeSlots`, `prefillingSlots`, `decodingSlots`).

const std = @import("std");
const kv = @import("quicksilver").kv;

const Allocator = std.mem.Allocator;

pub const INVALID_POS: u32 = std.math.maxInt(u32);
pub const DEFAULT_BYTES_PER_PAGE: u64 = 4096;

pub const Error = error{
    InvalidConfig,
    StaleHandle,
    InvalidState,
    ActiveLease,
    InvalidTransition,
    PoolExhausted,
    OutOfKvPages,
    InvalidRollback,
    InvalidPage,
    SequenceTooLong,
    WrongThread,
    OutOfMemory,
};

pub const SlotPhase = enum(u8) {
    free = 0,
    prefilling = 1,
    decoding = 2,
    finishing = 3,
};

pub const SsmCheckpoint = struct {
    token_pos: u32,
    state_handle: u64,
};

pub const RollbackResult = extern struct {
    new_kv_len: u32 = 0,
    rewound_tokens: u32 = 0,
    freed_pages: u32 = 0,
    checkpoint_pos: u32 = 0,
    restored_ssm_handle: u64 = 0,
};

pub const SlotInfo = extern struct {
    request_id: u64 = 0,
    seq_handle: u64 = 0,
    ssm_state_handle: u64 = 0,
    phase: u8 = 0,
    priority: u8 = 1,
    _pad0: [2]u8 = .{ 0, 0 },
    prompt_len: u32 = 0,
    prefilled_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    max_new_tokens: u32 = 0,
    kv_len: u32 = 0,
    kv_page_count: u32 = 0,
    _pad1: u32 = 0,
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
    handle: kv.SeqHandle = kv.SeqHandle.invalid,
    request_id: u64 = 0,
    phase: SlotPhase = .free,
    priority: u8 = 1,
    flags: u8 = 0,
    prompt_len: u32 = 0,
    prefilled_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    max_new_tokens: u32 = 0,
    cached_prefix_tokens: u32 = 0,
    prefix_leaf_node: u32 = 0,
    ssm_state_handle: u64 = 0,
    reserved_bytes: u64 = 0,
    enqueued_step: u64 = 0,
    /// Dense indices into `SlotPool`'s O(1) compacted handle arrays.
    active_pos: u32 = INVALID_POS,
    phase_pos: u32 = INVALID_POS,

    /// Per-slot token history (prompt tokens followed by emitted/accepted generated tokens).
    tokens: std.ArrayListUnmanaged(i32) = .empty,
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

    /// Return the SSM/GDN checkpoint handle recorded at exact `token_pos`, or 0 if none exists.
    pub fn ssmHandleAt(self: *const Slot, token_pos: u32) u64 {
        for (self.ssm_checkpoints.items) |cp| {
            if (cp.token_pos == token_pos) return cp.state_handle;
        }
        return 0;
    }

    fn deinitBuffers(self: *Slot, allocator: Allocator) void {
        self.tokens.deinit(allocator);
        self.ssm_checkpoints.deinit(allocator);
    }
};

pub const SlotPoolConfig = struct {
    /// Maximum concurrent active slots managed by this pool (`0` = inherit `ledger.config().max_slots`).
    max_slots: u32 = 0,
    /// Byte size per KV page for accounting (`0` = inherit `ledger.config().bytes_per_page`).
    bytes_per_page: u64 = 0,
};

fn mapLedgerError(err: kv.Error) Error {
    return switch (err) {
        error.StaleHandle => Error.StaleHandle,
        error.InvalidState => Error.InvalidState,
        error.ActiveLease => Error.ActiveLease,
        error.PoolExhausted => Error.PoolExhausted,
        error.OutOfPages => Error.OutOfKvPages,
        error.InvalidRewind => Error.InvalidRollback,
        error.InvalidPage => Error.InvalidPage,
        error.SequenceTooLong => Error.SequenceTooLong,
        error.WrongThread => Error.WrongThread,
        error.OutOfMemory => Error.OutOfMemory,
        else => Error.InvalidConfig,
    };
}

pub const SlotPool = struct {
    allocator: Allocator,
    ledger: *kv.Ledger,
    max_active_slots: u32,
    bytes_per_page: u64,
    slots: []Slot,

    // O(1) dense compacted active/phase SeqHandle arrays.
    active_slots: []kv.SeqHandle,
    active_count: usize = 0,
    prefilling_slots: []kv.SeqHandle,
    prefilling_count: usize = 0,
    decoding_slots: []kv.SeqHandle,
    decoding_count: usize = 0,

    pub fn init(allocator: Allocator, ledger: *kv.Ledger, cfg: SlotPoolConfig) Error!SlotPool {
        const lcfg = ledger.config();
        const eff_max: u32 = if (cfg.max_slots == 0) lcfg.max_slots else cfg.max_slots;
        const eff_bpp: u64 = if (cfg.bytes_per_page == 0) lcfg.bytes_per_page else cfg.bytes_per_page;
        if (eff_max == 0 or eff_max > lcfg.max_slots or eff_max >= INVALID_POS or
            lcfg.num_pages == 0 or lcfg.page_size == 0 or eff_bpp == 0)
        {
            return Error.InvalidConfig;
        }

        const n_ledger_slots: usize = lcfg.max_slots;
        const slots = allocator.alloc(Slot, n_ledger_slots) catch return Error.OutOfMemory;
        errdefer allocator.free(slots);
        for (slots) |*s| {
            s.* = .{};
        }

        const active_slots = allocator.alloc(kv.SeqHandle, eff_max) catch return Error.OutOfMemory;
        errdefer allocator.free(active_slots);
        const prefilling_slots = allocator.alloc(kv.SeqHandle, eff_max) catch return Error.OutOfMemory;
        errdefer allocator.free(prefilling_slots);
        const decoding_slots = allocator.alloc(kv.SeqHandle, eff_max) catch return Error.OutOfMemory;

        return .{
            .allocator = allocator,
            .ledger = ledger,
            .max_active_slots = eff_max,
            .bytes_per_page = eff_bpp,
            .slots = slots,
            .active_slots = active_slots,
            .prefilling_slots = prefilling_slots,
            .decoding_slots = decoding_slots,
        };
    }

    pub fn deinit(self: *SlotPool) void {
        for (self.slots) |*s| {
            if (s.phase != .free and s.handle.isValid()) {
                _ = self.ledger.end(s.handle, 0, null) catch {};
            }
            s.deinitBuffers(self.allocator);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.active_slots);
        self.allocator.free(self.prefilling_slots);
        self.allocator.free(self.decoding_slots);
    }

    pub fn pageSize(self: *const SlotPool) u32 {
        return self.ledger.config().page_size;
    }

    pub fn pagesForTokens(self: *const SlotPool, num_tokens: u32) u32 {
        if (num_tokens == 0) return 0;
        return std.math.divCeil(u32, num_tokens, self.pageSize()) catch unreachable;
    }

    pub fn freePageCount(self: *const SlotPool) u32 {
        return self.ledger.stats().free_pages;
    }

    pub fn usedPageCount(self: *const SlotPool) u32 {
        const st = self.ledger.stats();
        return st.num_pages - st.free_pages;
    }

    // ── O(1) Dense Slot Compaction Helpers ───────────────────────────────────

    fn addToActive(self: *SlotPool, handle: kv.SeqHandle) void {
        const pos: u32 = @intCast(self.active_count);
        self.active_slots[pos] = handle;
        self.slots[handle.slot].active_pos = pos;
        self.active_count += 1;
    }

    fn removeFromActive(self: *SlotPool, slot_idx: u32) void {
        const pos = self.slots[slot_idx].active_pos;
        if (pos == INVALID_POS) return;
        self.active_count -= 1;
        const last_pos: u32 = @intCast(self.active_count);
        if (pos != last_pos) {
            const moved_h = self.active_slots[last_pos];
            self.active_slots[pos] = moved_h;
            self.slots[moved_h.slot].active_pos = pos;
        }
        self.slots[slot_idx].active_pos = INVALID_POS;
    }

    fn addToPhaseList(self: *SlotPool, list: []kv.SeqHandle, count: *usize, handle: kv.SeqHandle) void {
        const pos: u32 = @intCast(count.*);
        list[pos] = handle;
        self.slots[handle.slot].phase_pos = pos;
        count.* += 1;
    }

    fn removeFromPhaseList(self: *SlotPool, list: []kv.SeqHandle, count: *usize, slot_idx: u32) void {
        const pos = self.slots[slot_idx].phase_pos;
        if (pos == INVALID_POS) return;
        count.* -= 1;
        const last_pos: u32 = @intCast(count.*);
        if (pos != last_pos) {
            const moved_h = list[last_pos];
            list[pos] = moved_h;
            self.slots[moved_h.slot].phase_pos = pos;
        }
        self.slots[slot_idx].phase_pos = INVALID_POS;
    }

    // ── Handle Resolution (`B08`) ────────────────────────────────────────────

    fn resolveSlot(self: *SlotPool, handle: kv.SeqHandle) Error!*Slot {
        if (!handle.isValid() or handle.slot >= self.slots.len) return Error.StaleHandle;
        const s = &self.slots[handle.slot];
        if (s.phase == .free or !s.handle.eql(handle)) return Error.StaleHandle;
        return s;
    }

    fn resolveSlotConst(self: *const SlotPool, handle: kv.SeqHandle) Error!*const Slot {
        if (!handle.isValid() or handle.slot >= self.slots.len) return Error.StaleHandle;
        const s = &self.slots[handle.slot];
        if (s.phase == .free or !s.handle.eql(handle)) return Error.StaleHandle;
        return s;
    }

    // ── Slot Lifecycle (`free -> prefilling -> decoding -> finishing -> free`) ─

    pub fn acquire(
        self: *SlotPool,
        request_id: u64,
        prompt_tokens: []const i32,
        max_new_tokens: u32,
        priority: u8,
        flags: u8,
    ) Error!kv.SeqHandle {
        if (prompt_tokens.len == 0) return Error.InvalidConfig;
        if (self.active_count >= self.max_active_slots) return Error.PoolExhausted;

        const handle = self.ledger.open() catch |err| return mapLedgerError(err);
        errdefer _ = self.ledger.end(handle, 0, null) catch {};

        const s = &self.slots[handle.slot];
        std.debug.assert(s.phase == .free);

        s.tokens.clearRetainingCapacity();
        s.tokens.appendSlice(self.allocator, prompt_tokens) catch return Error.OutOfMemory;
        s.ssm_checkpoints.clearRetainingCapacity();

        s.handle = handle;
        s.request_id = request_id;
        s.phase = .prefilling;
        s.priority = priority;
        s.flags = flags;
        s.prompt_len = @intCast(prompt_tokens.len);
        s.prefilled_tokens = 0;
        s.generated_tokens = 0;
        s.max_new_tokens = max_new_tokens;
        s.cached_prefix_tokens = 0;
        s.prefix_leaf_node = 0;
        s.ssm_state_handle = 0;
        s.reserved_bytes = 0;
        s.enqueued_step = 0;

        self.addToActive(handle);
        self.addToPhaseList(self.prefilling_slots, &self.prefilling_count, handle);
        return handle;
    }

    pub fn get(self: *SlotPool, handle: kv.SeqHandle) Error!*Slot {
        return self.resolveSlot(handle);
    }

    pub fn getConst(self: *const SlotPool, handle: kv.SeqHandle) Error!*const Slot {
        return self.resolveSlotConst(handle);
    }

    pub fn slotInfo(self: *const SlotPool, handle: kv.SeqHandle) Error!SlotInfo {
        const s = try self.resolveSlotConst(handle);
        const kv_len = self.ledger.seqLen(handle) catch |err| return mapLedgerError(err);
        const pages = self.ledger.seqPages(handle) catch |err| return mapLedgerError(err);
        return .{
            .request_id = s.request_id,
            .seq_handle = s.handle.toU64(),
            .ssm_state_handle = s.ssm_state_handle,
            .phase = @intFromEnum(s.phase),
            .priority = s.priority,
            .prompt_len = s.prompt_len,
            .prefilled_tokens = s.prefilled_tokens,
            .generated_tokens = s.generated_tokens,
            .max_new_tokens = s.max_new_tokens,
            .kv_len = kv_len,
            .kv_page_count = @intCast(pages.len),
        };
    }

    /// Strict slot lifecycle state transition:
    /// - `prefilling -> decoding`
    /// - `prefilling -> finishing`
    /// - `decoding   -> finishing`
    /// (`free -> prefilling` happens only via `acquire`; `finishing -> free` only via `release`.)
    pub fn transition(self: *SlotPool, handle: kv.SeqHandle, new_phase: SlotPhase) Error!void {
        const s = try self.resolveSlot(handle);
        if (s.phase == new_phase) return;

        switch (s.phase) {
            .prefilling => switch (new_phase) {
                .decoding => {
                    self.removeFromPhaseList(self.prefilling_slots, &self.prefilling_count, handle.slot);
                    self.addToPhaseList(self.decoding_slots, &self.decoding_count, handle);
                    s.phase = .decoding;
                },
                .finishing => {
                    self.removeFromPhaseList(self.prefilling_slots, &self.prefilling_count, handle.slot);
                    s.phase = .finishing;
                },
                else => return Error.InvalidTransition,
            },
            .decoding => switch (new_phase) {
                .finishing => {
                    self.removeFromPhaseList(self.decoding_slots, &self.decoding_count, handle.slot);
                    s.phase = .finishing;
                },
                else => return Error.InvalidTransition,
            },
            .free, .finishing => return Error.InvalidTransition,
        }
    }

    /// Release a `.finishing` slot via `ledger.end(handle, 0, null)`.
    /// If the sequence still has open leases (`B07`), the ledger transitions it to `.ending` and
    /// holds its pinned pages in `.draining` until completion; the slot cannot be re-acquired
    /// until the ledger recycles it with an incremented generation.
    pub fn release(self: *SlotPool, handle: kv.SeqHandle) Error!kv.EndResult {
        const s = try self.resolveSlot(handle);
        if (s.phase != .finishing) return Error.InvalidTransition;

        const end_res = self.ledger.end(handle, 0, null) catch |err| return mapLedgerError(err);

        s.tokens.clearRetainingCapacity();
        s.ssm_checkpoints.clearRetainingCapacity();

        self.removeFromActive(handle.slot);
        s.handle = kv.SeqHandle.invalid;
        s.phase = .free;
        s.request_id = 0;
        s.prompt_len = 0;
        s.prefilled_tokens = 0;
        s.generated_tokens = 0;
        s.max_new_tokens = 0;
        s.cached_prefix_tokens = 0;
        s.prefix_leaf_node = 0;
        s.ssm_state_handle = 0;
        s.reserved_bytes = 0;
        return end_res;
    }

    /// Transition an active slot to `.finishing` (if not already) and end it in the ledger.
    pub fn releaseImmediate(self: *SlotPool, handle: kv.SeqHandle) Error!kv.EndResult {
        const s = try self.resolveSlot(handle);
        if (s.phase != .finishing) {
            try self.transition(handle, .finishing);
        }
        return self.release(handle);
    }

    // ── Prefix Attach, Progress Commits, Token History & SSM Checkpoints ─────

    /// Attach token-verified prefix pages from `RadixPrefixCache` to a freshly-acquired
    /// `.prefilling` slot via `Ledger.attachPrefix` (`E07`, `B04`).
    pub fn attachPrefixPages(
        self: *SlotPool,
        handle: kv.SeqHandle,
        cached_pages: []const u32,
        leaf_node: u32,
        ssm_checkpoint_handle: u64,
    ) Error!u32 {
        const s = try self.resolveSlot(handle);
        if (s.phase != .prefilling) return Error.InvalidTransition;
        if (s.prefilled_tokens > 0) return Error.InvalidConfig;

        if (ssm_checkpoint_handle != 0) {
            s.ssm_checkpoints.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
        }
        const attached_tokens = self.ledger.attachPrefix(handle, cached_pages, s.tokens.items) catch |err| return mapLedgerError(err);
        if (attached_tokens == 0) return 0;

        s.prefix_leaf_node = leaf_node;
        s.cached_prefix_tokens = attached_tokens;
        s.prefilled_tokens = attached_tokens;

        if (ssm_checkpoint_handle != 0) {
            s.ssm_state_handle = ssm_checkpoint_handle;
            self.recordSsmCheckpoint(handle, attached_tokens, ssm_checkpoint_handle) catch unreachable;
        }
        return attached_tokens;
    }

    /// Record (or update) an SSM/GDN checkpoint handle at `token_pos`.
    pub fn recordSsmCheckpoint(self: *SlotPool, handle: kv.SeqHandle, token_pos: u32, state_handle: u64) Error!void {
        const s = try self.resolveSlot(handle);
        s.ssm_state_handle = state_handle;
        if (state_handle == 0) return;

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

    /// Advance prefill progress by `tokens_processed`, verifying the shared ledger has already
    /// committed at least that length via completed leases (`B02`, `B03`). Never allocates pages.
    pub fn advancePrefill(self: *SlotPool, handle: kv.SeqHandle, tokens_processed: u32, ssm_handle: u64) Error!void {
        const s = try self.resolveSlot(handle);
        if (s.phase != .prefilling) return Error.InvalidTransition;

        const state = self.ledger.seqState(handle) catch |err| return mapLedgerError(err);
        if (state != .live) return Error.InvalidState;

        const ledger_len = self.ledger.seqLen(handle) catch |err| return mapLedgerError(err);
        const new_pre = @min(s.prompt_len, s.prefilled_tokens +| tokens_processed);
        if (ledger_len < new_pre) return Error.InvalidState;

        s.prefilled_tokens = new_pre;
        if (ssm_handle != 0) {
            try self.recordSsmCheckpoint(handle, new_pre, ssm_handle);
        }
    }

    /// Record emitted/accepted decoded tokens on a `.decoding` slot and any SSM checkpoint at
    /// the ledger's committed `len` (`B02`, `B03`). Never allocates KV pages or fabricates `kv_len`.
    pub fn appendDecodedTokens(
        self: *SlotPool,
        handle: kv.SeqHandle,
        new_tokens: []const i32,
        ssm_handle: u64,
    ) Error!void {
        const s = try self.resolveSlot(handle);
        if (s.phase != .decoding) return Error.InvalidTransition;

        const state = self.ledger.seqState(handle) catch |err| return mapLedgerError(err);
        if (state != .live) return Error.InvalidState;
        const ledger_len = self.ledger.seqLen(handle) catch |err| return mapLedgerError(err);

        s.tokens.ensureUnusedCapacity(self.allocator, new_tokens.len) catch return Error.OutOfMemory;
        if (ssm_handle != 0) {
            s.ssm_checkpoints.ensureUnusedCapacity(self.allocator, 1) catch return Error.OutOfMemory;
        }
        s.tokens.appendSliceAssumeCapacity(new_tokens);
        s.generated_tokens +|= @intCast(new_tokens.len);
        if (ssm_handle != 0) {
            self.recordSsmCheckpoint(handle, ledger_len, ssm_handle) catch unreachable;
        }
    }

    /// Shrink-only rollback via `Ledger.rewind` (used on speculative rejection or partial prefill
    /// rewind). Keeps shared prefix pages read-only so subsequent appends trigger ledger COW (`B05`).
    pub fn rollbackTo(self: *SlotPool, handle: kv.SeqHandle, target_kv_len: u32) Error!RollbackResult {
        const s = try self.resolveSlot(handle);
        if (s.phase != .prefilling and s.phase != .decoding) return Error.InvalidTransition;

        const rw = self.ledger.rewind(handle, target_kv_len) catch |err| return mapLedgerError(err);

        if (rw.new_len >= s.prompt_len) {
            s.generated_tokens = rw.new_len - s.prompt_len;
            if (s.tokens.items.len > rw.new_len) {
                s.tokens.shrinkRetainingCapacity(rw.new_len);
            }
        } else {
            s.generated_tokens = 0;
            s.prefilled_tokens = rw.new_len;
            if (s.tokens.items.len > s.prompt_len) {
                s.tokens.shrinkRetainingCapacity(s.prompt_len);
            }
            // If a decoding slot rewound back into its prompt (e.g. E02 full-prefix-hit last-token
            // re-prefill), move it back to the prefilling list so the planner schedules the tail.
            if (s.phase == .decoding) {
                self.removeFromPhaseList(self.decoding_slots, &self.decoding_count, handle.slot);
                self.addToPhaseList(self.prefilling_slots, &self.prefilling_count, handle);
                s.phase = .prefilling;
            }
        }

        // Truncate SSM checkpoints past `rw.new_len` and restore latest valid handle.
        while (s.ssm_checkpoints.items.len > 0 and
            s.ssm_checkpoints.items[s.ssm_checkpoints.items.len - 1].token_pos > rw.new_len)
        {
            _ = s.ssm_checkpoints.pop();
        }
        var restored_handle: u64 = 0;
        var checkpoint_pos: u32 = 0;
        if (s.ssm_checkpoints.items.len > 0) {
            const last = s.ssm_checkpoints.items[s.ssm_checkpoints.items.len - 1];
            restored_handle = last.state_handle;
            checkpoint_pos = last.token_pos;
        }
        s.ssm_state_handle = restored_handle;

        return .{
            .new_kv_len = rw.new_len,
            .rewound_tokens = rw.rewound_tokens,
            .freed_pages = rw.freed_pages,
            .checkpoint_pos = checkpoint_pos,
            .restored_ssm_handle = restored_handle,
        };
    }

    /// Speculative-decode rejection rewind: drops `rejected_tokens` from ledger `len` on a
    /// `.decoding` slot (clamped at `prompt_len` so prompt KV is never corrupted).
    pub fn rewindSpeculative(self: *SlotPool, handle: kv.SeqHandle, rejected_tokens: u32) Error!RollbackResult {
        const s = try self.resolveSlot(handle);
        if (s.phase != .decoding) return Error.InvalidTransition;
        const cur_len = self.ledger.seqLen(handle) catch |err| return mapLedgerError(err);
        const target = @max(s.prompt_len, cur_len -| rejected_tokens);
        return self.rollbackTo(handle, target);
    }

    // ── O(1) Compacted Active / Phase Slices ─────────────────────────────────

    pub fn activeSlots(self: *const SlotPool) []const kv.SeqHandle {
        return self.active_slots[0..self.active_count];
    }

    pub fn prefillingSlots(self: *const SlotPool) []const kv.SeqHandle {
        return self.prefilling_slots[0..self.prefilling_count];
    }

    pub fn decodingSlots(self: *const SlotPool) []const kv.SeqHandle {
        return self.decoding_slots[0..self.decoding_count];
    }

    /// Free slot capacity considering BOTH this pool's active cap and the shared ledger's
    /// non-live / non-ending / non-retired free slots.
    pub fn freeSlotCount(self: *const SlotPool) u32 {
        const pool_rem: u32 = self.max_active_slots -| @as(u32, @intCast(self.active_count));
        const st = self.ledger.stats();
        const used_in_ledger = st.live_slots +| st.failed_slots +| st.ending_slots +| st.retired_slots;
        const ledger_free = st.max_slots -| used_in_ledger;
        return @min(pool_rem, ledger_free);
    }

    pub fn stats(self: *const SlotPool) SlotPoolStats {
        const lst = self.ledger.stats();
        return .{
            .max_slots = self.max_active_slots,
            .active_slots = @intCast(self.active_count),
            .prefilling_slots = @intCast(self.prefilling_count),
            .decoding_slots = @intCast(self.decoding_count),
            .total_pages = lst.num_pages,
            .free_pages = lst.free_pages,
            .page_size = lst.page_size,
        };
    }
};
